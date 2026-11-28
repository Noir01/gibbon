{-# OPTIONS_GHC -fno-warn-name-shadowing #-}
{-# OPTIONS_GHC -Wno-type-defaults #-}

-- | Direct L4 -> CUDA C++ code generator.
--
-- Compiles L4 programs to CUDA C++ (.cu):
--   * Pure / read-only / buffer-safe functions are emitted as __host__ __device__
--     with byte-safe unaligned packed reads/writes (avoiding CUDA's misaligned
--     address traps on Gibbon's 1-byte-tag packed trees).
--   * Data-parallel vector-fill loops (stdlib generate/map/append/update and
--     user-written inplacevupdate loops) are automatically detected and
--     dispatched as __global__ CUDA kernels on the GPU.
--   * All Gibbon regions and vectors are backed by slab-allocated CUDA Unified
--     Memory (gibbon_ptx_rts.h), preserving host/device pointer identity
--     for RAN shortcuts, multi-chunk redirections, and indirections.

module Gibbon.Passes.CodegenPTX
  ( codegenPTXProg
  ) where

import           Control.Monad (forM_, foldM, when)
import           Control.Monad.State.Strict
import qualified Data.List as L
import qualified Data.Map as M
import           Data.Maybe (mapMaybe)
import qualified Data.Set as S
import           GHC.Float (castFloatToWord32)
import           Text.Printf (printf)

import           Gibbon.Common
import qualified Gibbon.Language as GL
import           Gibbon.L2.Syntax (Multiplicity(..))
import           Gibbon.L4.Syntax
import           Gibbon.Passes.Codegen (harvestStructTys, makeName, rewriteReturns)

--------------------------------------------------------------------------------
-- * Public entrypoint

codegenPTXProg :: Config -> Prog -> IO String
codegenPTXProg cfg prg@(Prog info_tbl sym_tbl funs mtal) = do
  let init_fun_env = M.fromList
        [ (funName fn, (map snd (funArgs fn), funRetTy fn)) | fn <- funs ]
      fun_map      = M.fromList [ (funName fn, fn) | fn <- funs ]
      sort_fns     = collectSortFns prg
      device_fns   = computeDeviceSafeFns funs sort_fns
      vec_loops    = M.fromList $ mapMaybe (\fn -> (funName fn,) <$> detectVectorLoop device_fns fn) funs
      vec_reduces  = M.fromList $ mapMaybe (\fn -> (funName fn,) <$> detectVectorReduce device_fns vec_loops fn) funs
      struct_tys   = L.nub $ uniqueDicts $ S.toList $ harvestStructTys prg

      (bodyStr, _) = runPassM cfg 0 $ do
        let structsStr = unlines (map emitStructDef struct_tys)
            enumStr    = emitGibTypesEnum info_tbl
            infoStr    = emitInitInfoTable info_tbl
            symStr     = emitInitSymTable sym_tbl
            protosStr  = unlines (concatMap (emitFunProto device_fns sort_fns vec_loops) funs)
        funsStrs <- mapM (emitFunDef init_fun_env fun_map device_fns sort_fns vec_loops vec_reduces) funs
        mainStr  <- emitMain cfg init_fun_env mtal
        pure $ unlines
          [ ptxHeader
          , "// ---- Product Structs ----"
          , structsStr
          , "// ---- Datatype Info & Symbol Tables ----"
          , enumStr
          , infoStr
          , symStr
          , "// ---- Function Prototypes ----"
          , protosStr
          , "// ---- Function Definitions & CUDA Kernels ----"
          , unlines funsStrs
          , "// ---- Main ----"
          , mainStr
          ]
  return bodyStr

--------------------------------------------------------------------------------
-- * Header

ptxHeader :: String
ptxHeader = unlines
  [ "/* Gibbon Direct-PTX GPU backend generated program (zero nvcc). */"
  , ""
  , "#include \"gibbon_ptx_rts.h\""
  , ""
  , "#include <assert.h>"
  , "#include <stdio.h>"
  , "#include <stdlib.h>"
  , "#include <stdint.h>"
  , "#include <inttypes.h>"
  , "#include <math.h>"
  , "#include <stdbool.h>"
  , "#include <string.h>"
  , "#include <time.h>"
  , "#include <sys/mman.h>"
  , "#include <sys/resource.h>"
  , "#include <sys/stat.h>"
  , "#include <unistd.h>"
  , "#include <fcntl.h>"
  , "#include <stdarg.h>"
  , "#include <errno.h>"
  , ""
  ]

--------------------------------------------------------------------------------
-- * Device-safety analysis (fixed point over call graph)

-- | Primitives that can execute directly inside __device__ code.
isDeviceSafePrim :: Prim -> Bool
isDeviceSafePrim p = case p of
  AddP            -> True
  SubP            -> True
  MulP            -> True
  DivP            -> True
  ModP            -> True
  EqP             -> True
  LtP             -> True
  GtP             -> True
  LtEqP           -> True
  GtEqP           -> True
  EqSymP          -> True
  ExpP            -> True
  FSqrtP          -> True
  FTanP           -> True
  FloatToIntP     -> True
  IntToFloatP     -> True
  OrP             -> True
  AndP            -> True
  ReadTag         -> True
  WriteTag        -> True
  ReadScalar _    -> True
  WriteScalar _   -> True
  ReadCursor      -> True
  WriteCursor     -> True
  TagCursor       -> True
  ReadTaggedCursor  -> True
  WriteTaggedCursor -> True
  SizeOfPacked    -> True
  SizeOfScalar    -> True
  GetFirstWord    -> True
  VNthP _         -> True
  VLengthP _      -> True
  InplaceVUpdateP _ -> True
  CastPtr         -> True
  IndexCursorArray -> True
  _               -> False

isDeviceSafeTail :: S.Set Var -> Tail -> Bool
isDeviceSafeTail devFns = go
  where
    go tl = case tl of
      EndOfMain             -> False
      RetValsT _            -> True
      AssnValsT _ mb        -> maybe True go mb
      LetCallT True _ _ _ _ -> False
      LetCallT False _ r _ b -> S.member r devFns && go b
      LetPrimCallT _ p _ b  -> isDeviceSafePrim p && go b
      LetTrivT _ b          -> go b
      LetIfT _ (_, a, c) b  -> go a && go c && go b
      LetUnpackT _ _ b      -> go b
      LetAllocT _ _ _       -> False
      LetAvailT _ b         -> go b
      IfT _ a b             -> go a && go b
      ErrT _                -> True
      LetTimedT{}           -> False
      Switch _ _ alts mb    -> allAlts alts && maybe True go mb
      TailCall r _          -> S.member r devFns
      Goto _                -> True
      LetArenaT{}           -> False

    allAlts (TagAlts ls) = all (go . snd) ls
    allAlts (IntAlts ls) = all (go . snd) ls

computeDeviceSafeFns :: [FunDecl] -> S.Set Var -> S.Set Var
computeDeviceSafeFns funs sortFns =
  let initSet = S.fromList [ funName fn | fn <- funs, not (S.member (funName fn) sortFns) ]
      step s  = S.fromList [ funName fn | fn <- funs
                                        , S.member (funName fn) s
                                        , isDeviceSafeTail s (funBody fn) ]
      fixp s  = let s' = step s in if s' == s then s else fixp s'
  in fixp initSet

--------------------------------------------------------------------------------
-- * Data-parallel vector-fill loop detection

data VectorLoopSpec = VectorLoopSpec
  { vlsVecParam  :: Var
  , vlsVecElemTy :: Ty
  , vlsIdxParam  :: Var
  , vlsEndParam  :: Var
  , vlsBaseRet   :: [Triv] -- ^ Base-case return values (e.g. [vec] or [end_r, vec])
  , vlsStepTail  :: Tail   -- ^ Loop body with trailing recursive call stripped
  }

-- | Detect canonical Gibbon data-parallel vector-fill loops:
--   fn(args..., vec, idx, end) -> Vector elty  (or ProdTy [..., Vector elty, ...])
--     if idx == end (or idx >= end / idx < end) then return (..., vec)
--     else ... inplacevupdate vec idx val ... fn(args..., vec1, idx+1, end)
detectVectorLoop :: S.Set Var -> FunDecl -> Maybe VectorLoopSpec
detectVectorLoop devFns (FunDecl fnName args retTy body _) = do
  elty <- extractVecRetTy retTy
  case body of
    LetPrimCallT [(cmpV, BoolTy)] cmpPrim [VarTriv a, VarTriv b]
                 (IfT (VarTriv cmpV') brTrue brFalse)
      | cmpV == cmpV' -> do
          (idxV, endV, baseBr, stepBr) <- matchLoopCond cmpPrim a b brTrue brFalse
          guardIntParam idxV
          guardIntParam endV
          baseRetTrivs <- matchBaseRet baseBr
          vecV <- findVecParam elty baseRetTrivs
          stepBody <- extractLoopStep fnName args vecV elty idxV endV stepBr
          -- Verify stepBody is device-safe and has no loop-carried reads of vecV
          if isDeviceSafeTail devFns stepBody && noVecReads vecV stepBody
             then Just (VectorLoopSpec vecV elty idxV endV baseRetTrivs stepBody)
             else Nothing
    _ -> Nothing
  where
    argMap = M.fromList args
    extractVecRetTy (VectorTy t) = Just t
    extractVecRetTy (ProdTy ts)  = case [ t | VectorTy t <- ts ] of
                                     [t] -> Just t
                                     _   -> Nothing
    extractVecRetTy _            = Nothing

    guardIntParam v = case M.lookup v argMap of
      Just IntTy -> Just ()
      _          -> Nothing

    matchLoopCond EqP   a b bt bf = Just (a, b, bt, bf)
    matchLoopCond GtEqP a b bt bf = Just (a, b, bt, bf)
    matchLoopCond LtP   a b bt bf = Just (a, b, bf, bt)
    matchLoopCond _     _ _ _  _  = Nothing

    matchBaseRet (RetValsT ts) | all isParamTriv ts = Just ts
    matchBaseRet _                                  = Nothing

    isParamTriv (VarTriv v) = M.member v argMap
    isParamTriv _           = False

    findVecParam elty ts =
      case [ v | VarTriv v <- ts, M.lookup v argMap == Just (VectorTy elty) ] of
        [v] -> Just v
        _   -> Nothing

-- | Walk the step branch, check that it performs an InplaceVUpdateP on vecV at
-- idxV, computes nextIdx = idxV + 1, and ends with a self-recursive call
-- passing all other params unchanged. Returns the step tail with the trailing
-- recursive call replaced by RetValsT [].
extractLoopStep :: Var -> [(Var, Ty)] -> Var -> Ty -> Var -> Var -> Tail -> Maybe Tail
extractLoopStep fnName args vecV _elty idxV _endV tl0 = go M.empty Nothing tl0
  where
    paramNames = map fst args

    go :: M.Map Var (Prim, [Triv]) -> Maybe Var -> Tail -> Maybe Tail
    go prims updatedVec tl = case tl of
      LetPrimCallT [(v, _)] p@(InplaceVUpdateP _) rnds@[VarTriv uv, VarTriv ui, _val] bod
        | uv == vecV && ui == idxV -> do
            bod' <- go (M.insert v (p, rnds) prims) (Just v) bod
            Just (LetPrimCallT [(v, VectorTy _elty)] p rnds bod')
      LetPrimCallT bnds p rnds bod -> do
        let prims' = case bnds of
                       [(v, _)] -> M.insert v (p, rnds) prims
                       _        -> prims
        bod' <- go prims' updatedVec bod
        Just (LetPrimCallT bnds p rnds bod')
      LetCallT False bnds r rnds (RetValsT retTrivs)
        | r == fnName && map (VarTriv . fst) bnds == retTrivs ->
            checkRecCall prims updatedVec rnds
      LetCallT False bnds r rnds bod -> do
        bod' <- go prims updatedVec bod
        Just (LetCallT False bnds r rnds bod')
      LetTrivT bnd bod -> do
        bod' <- go prims updatedVec bod
        Just (LetTrivT bnd bod')
      LetIfT bnds ife bod -> do
        bod' <- go prims updatedVec bod
        Just (LetIfT bnds ife bod')
      TailCall r rnds
        | r == fnName ->
            checkRecCall prims updatedVec rnds
      _ -> Nothing

    checkRecCall prims (Just vec1) rnds
      | length rnds == length paramNames
      , all (checkArg prims vec1) (zip paramNames rnds) = Just (RetValsT [])
    checkRecCall _ _ _ = Nothing

    checkArg prims vec1 (p, arg)
      | p == vecV = arg == VarTriv vec1
      | p == idxV = isIdxPlusOne prims arg
      | otherwise = arg == VarTriv p

    isIdxPlusOne prims (VarTriv v) =
      case M.lookup v prims of
        Just (AddP, [VarTriv a, IntTriv 1]) -> a == idxV
        Just (AddP, [IntTriv 1, VarTriv a]) -> a == idxV
        _                                   -> False
    isIdxPlusOne _ _ = False

-- | Ensure the output vector `vecV` is not read or aliased anywhere in the loop
-- body outside the single `InplaceVUpdateP` on `vecV`, preventing parallel
-- offload of loops with loop-carried dependencies (e.g., prefix sums).
noVecReads :: Var -> Tail -> Bool
noVecReads vecV = go
  where
    mentionsVec tr = case tr of
      VarTriv v    -> v == vecV
      ProdTriv ts  -> any mentionsVec ts
      ProjTriv _ t -> mentionsVec t
      _            -> False

    go tl = case tl of
      EndOfMain -> True
      RetValsT ts -> not (any mentionsVec ts)
      AssnValsT ls mb ->
        not (any (\(_, _, tr) -> mentionsVec tr) ls) && maybe True go mb
      LetCallT _ _ _ rnds b ->
        not (any mentionsVec rnds) && go b
      LetPrimCallT _ (InplaceVUpdateP _) [VarTriv uv, idxT, valT] b
        | uv == vecV ->
            not (mentionsVec idxT) && not (mentionsVec valT) && go b
      LetPrimCallT _ _ rnds b ->
        not (any mentionsVec rnds) && go b
      LetTrivT (_, _, tr) b -> not (mentionsVec tr) && go b
      LetIfT _ (tst, a, c) b ->
        not (mentionsVec tst) && go a && go c && go b
      LetUnpackT _ scrt b -> scrt /= vecV && go b
      LetAllocT _ vals b -> not (any (mentionsVec . snd) vals) && go b
      LetAvailT _ b -> go b
      IfT tst a b -> not (mentionsVec tst) && go a && go b
      ErrT _ -> True
      LetTimedT _ _ t b -> go t && go b
      Switch _ tr alts mb ->
        not (mentionsVec tr) && allAlts alts && maybe True go mb
      TailCall _ rnds -> not (any mentionsVec rnds)
      Goto _ -> True
      LetArenaT _ b -> go b

    allAlts (TagAlts ls) = all (go . snd) ls
    allAlts (IntAlts ls) = all (go . snd) ls

--------------------------------------------------------------------------------
-- * Sort-function collection (same as Codegen.hs)

collectSortFns :: Prog -> S.Set Var
collectSortFns (Prog _ _ funs mtal) = foldl go S.empty allTails
  where
    allTails = (case mtal of Just (PrintExp t) -> [t]; Nothing -> []) ++ map funBody funs
    go acc tl = case tl of
      EndOfMain -> acc
      RetValsT{} -> acc
      AssnValsT _ mb -> maybe acc (go acc) mb
      LetCallT{bod} -> go acc bod
      LetPrimCallT{prim, bod, rands} ->
        case prim of
          VSortP{}        -> let [_, VarTriv fp] = rands in go (S.insert fp acc) bod
          InplaceVSortP{} -> let [_, VarTriv fp] = rands in go (S.insert fp acc) bod
          _               -> go acc bod
      LetTrivT{bod} -> go acc bod
      LetIfT{ife=(_,a,b), bod} -> go (go (go acc a) b) bod
      LetUnpackT{bod} -> go acc bod
      LetAllocT{bod}  -> go acc bod
      LetAvailT{bod}  -> go acc bod
      IfT{con, els}   -> go (go acc con) els
      ErrT{}          -> acc
      LetTimedT{timed, bod} -> go (go acc timed) bod
      Switch _ _ alts mb ->
        let acc1 = maybe acc (go acc) mb
            ls = case alts of TagAlts xs -> map snd xs; IntAlts xs -> map snd xs
        in foldr (\b a -> go a b) acc1 ls
      TailCall{} -> acc
      Goto{} -> acc
      LetArenaT{bod} -> go acc bod

--------------------------------------------------------------------------------
-- * Identifier & type rendering

cidStr :: Var -> String
cidStr v = sanitizeCpp (fromVar v)

sanitizeCpp :: String -> String
sanitizeCpp s
  | s `elem` cppKeywords = "gib_kw_" ++ s
  | otherwise            = s
  where
    cppKeywords =
      [ "new", "delete", "class", "template", "typename", "namespace"
      , "public", "private", "protected", "virtual", "override", "final"
      , "operator", "this", "try", "catch", "throw", "using", "bool"
      , "true", "false", "and", "or", "not", "xor", "friend", "mutable"
      , "explicit", "export", "import", "module", "co_await", "co_yield"
      ]

emitTy :: Ty -> String
emitTy ty = case ty of
  IntTy            -> "GibInt"
  CharTy           -> "GibChar"
  FloatTy          -> "GibFloat"
  BoolTy           -> "GibBool"
  TagTyPacked      -> "GibPackedTag"
  TagTyBoxed       -> "GibBoxedTag"
  SymTy            -> "GibSym"
  PtrTy            -> "GibPtr"
  CursorTy         -> "GibCursor"
  CursorArrayTy _  -> "GibCursor*"
  RegionTy         -> "GibChunk"
  ChunkTy          -> "GibChunk"
  ProdTy []        -> "unsigned char"
  ProdTy ts        -> makeName ts
  SymDictTy _ _    -> "GibSymDict"
  SymSetTy         -> "GibSymSet*"
  SymHashTy        -> "GibSymHash*"
  IntHashTy        -> "GibIntHash*"
  ArenaTy          -> "GibArena*"
  VectorTy{}       -> "GibVector*"
  ListTy{}         -> "GibList*"
  PDictTy{}        -> "GibPDict*"

emitStructDef :: [Ty] -> String
emitStructDef tys =
  let name = makeName tys
      fields = [ "    " ++ emitTy t ++ " field" ++ show i ++ ";" | (t, i) <- zip tys [0 :: Int ..] ]
  in unlines (["typedef struct " ++ name ++ "_struct {"] ++ fields ++ ["} " ++ name ++ ";"])

uniqueDicts :: [[Ty]] -> [[Ty]]
uniqueDicts = L.nubBy (\a b -> makeName a == makeName b)

--------------------------------------------------------------------------------
-- * InfoTable & SymTable

builtinFieldTys :: [String]
builtinFieldTys = ["GibInt", "GibFloat", "GibSym", "GibBool", "GibVector", "GibList", "GibCursor"]

emitGibTypesEnum :: InfoTable -> String
emitGibTypesEnum info_tbl =
  let decls = map (++ "_T") (builtinFieldTys ++ M.keys info_tbl)
  in "typedef enum { " ++ L.intercalate ", " decls ++ " } GibDatatype;"

emitInitSymTable :: SymTable -> String
emitInitSymTable sym_tbl =
  let stmts = map emitOne (M.toList sym_tbl)
      emitOne (k, v) = case v of
        "NEWLINE"    -> "    gib_set_newline(" ++ show k ++ ");"
        "COMMA"      -> "    gib_set_comma(" ++ show k ++ ");"
        "SPACE"      -> "    gib_set_space(" ++ show k ++ ");"
        "LEFTPAREN"  -> "    gib_set_leftparen(" ++ show k ++ ");"
        "RIGHTPAREN" -> "    gib_set_rightparen(" ++ show k ++ ");"
        _            -> "    gib_add_symbol(" ++ show k ++ ", (char*)" ++ show v ++ ");"
  in unlines (["void symbol_table_initialize(void) {"] ++ stmts ++ ["}"])

emitInitInfoTable :: InfoTable -> String
emitInitInfoTable info_tbl =
  let infoLen = length info_tbl + length builtinFieldTys
      maxFields = max 1 $ M.foldr
        (\tyc acc -> max acc $ M.foldrWithKey
          (\dcon DataConInfo{num_scalars, num_packed} a ->
             if GL.isIndirectionTag dcon then a else max a (num_scalars + num_packed))
          0 tyc)
        0 info_tbl
      inserts = concatMap emitTyCon (M.toList info_tbl)
      emitTyCon (tycon, tycInfo) = concatMap (emitDCon tycon) (M.toList tycInfo)
      emitDCon tycon (dcon, DataConInfo dtag sbytes nshort nscal npack ftys)
        | GL.isIndirectionTag dcon = []
        | otherwise =
            let pftys = filter GL.isPackedTy ftys
                setFlds =
                  [ "    field_tys[" ++ show i ++ "] = " ++
                    (case t of GL.PackedTy tc _ -> tc; _ -> emitTy (fromL3Ty t)) ++ "_T;"
                  | (t, i) <- zip pftys [0 :: Int ..] ]
                call = "    error = gib_info_table_insert_packed_dcon(" ++ tycon ++ "_T, "
                       ++ show dtag ++ ", " ++ show sbytes ++ ", " ++ show nshort ++ ", "
                       ++ show nscal ++ ", " ++ show npack ++ ", field_tys, " ++ show npack ++ ");"
            in setFlds ++ [call]
  in unlines $
       [ "void info_table_initialize(void) {"
       , "    int error = gib_info_table_initialize(" ++ show infoLen ++ ");"
       , "    if (error < 0) { fprintf(stderr, \"Couldn't initialize info table: %d\\n\", error); exit(1); }"
       , "    uint32_t field_tys[" ++ show maxFields ++ "];"
       ] ++ inserts ++
       [ "    gib_info_table_finalize();"
       , "}"
       ]

--------------------------------------------------------------------------------
-- * Function prototypes & definitions

emitFunProto :: S.Set Var -> S.Set Var -> M.Map Var VectorLoopSpec -> FunDecl -> [String]
emitFunProto _devFns sortFns _vecLoops (FunDecl nam args retTy _ _) =
  let nam'   = if S.member nam sortFns then varAppend nam "_original" else nam
      params = L.intercalate ", " [ emitTy t ++ " " ++ cidStr v | (v, t) <- args ]
      mainP  = emitTy retTy ++ " " ++ cidStr nam' ++ "(" ++ params ++ ");"
      sortP  = if S.member nam sortFns
               then ["int " ++ cidStr nam ++ "(const void *a, const void *b);"]
               else []
  in [mainP] ++ sortP

type VEnv = M.Map Var Ty
type FEnv = M.Map Var ([Ty], Ty)

emitFunDef :: FEnv -> M.Map Var FunDecl -> S.Set Var -> S.Set Var -> M.Map Var VectorLoopSpec -> M.Map Var VectorReduceSpec -> FunDecl -> PassM String
emitFunDef fenv funMap devFns sortFns vecLoops vecReduces fd@(FunDecl nam args retTy tal _) = do
  let nam'   = if S.member nam sortFns then varAppend nam "_original" else nam
      params = L.intercalate ", " [ emitTy t ++ " " ++ cidStr v | (v, t) <- args ]
      venv   = M.fromList args

  case (M.lookup nam vecLoops, M.lookup nam vecReduces) of
    (Just vls, _) -> do
      let idxS = cidStr (vlsIdxParam vls)
          endS = cidStr (vlsEndParam vls)
          kName = cidStr nam ++ "_ptx_kernel"
          mTree = pickTreeCursor args
          hasTree = case mTree of Just _ -> True; Nothing -> False
          ptxSrc = emitPtxKernelModule fenv funMap devFns nam args vls
          ptxCString = unlines $
            ("static const char " ++ cidStr nam ++ "_ptx_src[] =") :
            [ "    " ++ show (l ++ "\n") | l <- lines ptxSrc ] ++
            [ "    ;" ]
          smemDecl = case mTree of
            Just tc -> ["        uint64_t _gib_smem_len = gib_ptx_smem_window(" ++ cidStr tc ++ ");"]
            Nothing -> []
          paramAddrs = L.intercalate ", " ([ "&" ++ cidStr v | (v, _) <- args ] ++ ["&_gib_smem_len" | hasTree])

      cpuBody <- emitTail False True venv fenv sortFns (vlsStepTail vls) (ProdTy []) 8
      let retExpr = case vlsBaseRet vls of
                      [tr] -> emitTriv venv tr
                      ts   -> "(" ++ emitTy retTy ++ "){" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "}"
          hostStr = unlines $
            [ ptxCString
            , emitTy retTy ++ " " ++ cidStr nam ++ "(" ++ params ++ ") {"
            , "    GibInt _gib_n = " ++ endS ++ " - " ++ idxS ++ ";"
            , "    if (_gib_n > 0 && _gib_n >= gib_ptx_get_threshold()) {"
            , "        static CUfunction _gib_kfn = NULL;"
            , "        if (!_gib_kfn) _gib_kfn = gib_ptx_load_kernel(" ++ cidStr nam ++ "_ptx_src, \"" ++ kName ++ "\");"
            , "        gib_ptx_prefetch_all();"
            ] ++ smemDecl ++
            [ "        int _gib_bs = gib_ptx_get_block_size();"
            , "        int _gib_grid = (int)((_gib_n + _gib_bs - 1) / _gib_bs);"
            , "        void *_gib_params[] = { " ++ paramAddrs ++ " };"
            , "        gib_ptx_launch(_gib_kfn, _gib_grid, _gib_bs, _gib_params);"
            , "        " ++ idxS ++ " = " ++ endS ++ ";"
            , "        return " ++ retExpr ++ ";"
            , "    }"
            , "    for (; " ++ idxS ++ " < " ++ endS ++ "; " ++ idxS ++ "++) {"
            ] ++ cpuBody ++
            [ "    }"
            , "    return " ++ retExpr ++ ";"
            , "}"
            ]
      pure hostStr

    (Nothing, Just vrs) -> do
      let idxS   = cidStr (vrsIdxParam vrs)
          endS   = cidStr (vrsEndParam vrs)
          accV   = vrsAccParam vrs
          accT   = vrsAccTy vrs
          accS   = cidStr accV
          kName  = cidStr nam ++ "_ptx_reduce_kernel"
          mTree  = pickTreeCursor args
          hasTree = case mTree of Just _ -> True; Nothing -> False
          ptxSrc = emitPtxReduceModule fenv funMap devFns nam args vrs
          ptxCString = unlines $
            ("static const char " ++ cidStr nam ++ "_ptx_src[] =") :
            [ "    " ++ show (l ++ "\n") | l <- lines ptxSrc ] ++
            [ "    ;" ]
          smemDecl = case mTree of
            Just tc -> ["        uint64_t _gib_smem_len = gib_ptx_smem_window(" ++ cidStr tc ++ ");"]
            Nothing -> []
          paramAddrs = L.intercalate ", " ([ "&" ++ cidStr v | (v, _) <- args, v /= accV ]
                                           ++ ["&_gib_smem_len" | hasTree]
                                           ++ ["&_gib_d_out"])
          (bufFn, readFn, zeroLit) = case accT of
            FloatTy -> ("gib_ptx_reduce_f32_buf", "gib_ptx_reduce_f32_readback", "0.0f")
            _       -> ("gib_ptx_reduce_i64_buf", "gib_ptx_reduce_i64_readback", "0LL")
          venvK = M.insert (toVar "_gib_contrib") accT venv
      cpuBody <- emitTail False True venvK fenv sortFns (vrsStepTail vrs) (ProdTy []) 8
      let retExpr = case vrsBaseRet vrs of
                      [tr] -> emitTriv venv tr
                      ts   -> "(" ++ emitTy retTy ++ "){" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "}"
          hostStr = unlines $
            [ ptxCString
            , emitTy retTy ++ " " ++ cidStr nam ++ "(" ++ params ++ ") {"
            , "    GibInt _gib_n = " ++ endS ++ " - " ++ idxS ++ ";"
            , "    if (_gib_n > 0 && _gib_n >= gib_ptx_get_threshold()) {"
            , "        static CUfunction _gib_kfn = NULL;"
            , "        if (!_gib_kfn) _gib_kfn = gib_ptx_load_kernel(" ++ cidStr nam ++ "_ptx_src, \"" ++ kName ++ "\");"
            , "        gib_ptx_prefetch_all();"
            ] ++ smemDecl ++
            [ "        int _gib_bs = gib_ptx_get_block_size();"
            , "        int _gib_grid = (int)((_gib_n + _gib_bs - 1) / _gib_bs);"
            , "        if (_gib_grid > 1024) _gib_grid = 1024;"
            , "        CUdeviceptr _gib_d_out = " ++ bufFn ++ "();"
            , "        void *_gib_params[] = { " ++ paramAddrs ++ " };"
            , "        gib_ptx_launch_nosync(_gib_kfn, _gib_grid, _gib_bs, _gib_params);"
            , "        " ++ accS ++ " += " ++ readFn ++ "(_gib_d_out);"
            , "        " ++ idxS ++ " = " ++ endS ++ ";"
            , "        return " ++ retExpr ++ ";"
            , "    }"
            , "    for (; " ++ idxS ++ " < " ++ endS ++ "; " ++ idxS ++ "++) {"
            , "        " ++ emitTy accT ++ " _gib_contrib = " ++ zeroLit ++ ";"
            ] ++ cpuBody ++
            [ "        " ++ accS ++ " += _gib_contrib;"
            , "    }"
            , "    return " ++ retExpr ++ ";"
            , "}"
            ]
      pure hostStr

    (Nothing, Nothing) -> do
      bodyLines <- emitTail False False venv fenv sortFns tal retTy 4
      let fnStr = unlines $
            [ emitTy retTy ++ " " ++ cidStr nam' ++ "(" ++ params ++ ") {" ]
            ++ bodyLines ++
            [ "}" ]
      sortStr <- if S.member nam sortFns
                 then pure ("\n" ++ emitSortWrapper fd)
                 else pure ""
      pure (fnStr ++ sortStr)

emitSortWrapper :: FunDecl -> String
emitSortWrapper (FunDecl nam args _ _ _) =
  let nam' = varAppend nam "_original"
      [(v0, ty0), (v1, ty1)] = args
  in unlines
       [ "int " ++ cidStr nam ++ "(const void *a, const void *b) {"
       , "    " ++ emitTy ty0 ++ " " ++ cidStr v0 ++ " = *(const " ++ emitTy ty0 ++ " *)a;"
       , "    " ++ emitTy ty1 ++ " " ++ cidStr v1 ++ " = *(const " ++ emitTy ty1 ++ " *)b;"
       , "    return (int)" ++ cidStr nam' ++ "(" ++ cidStr v0 ++ ", " ++ cidStr v1 ++ ");"
       , "}"
       ]

emitMain :: Config -> FEnv -> Maybe MainExp -> PassM String
emitMain _cfg fenv mtal = do
  body <- case mtal of
            Just (PrintExp t) -> emitTail False False M.empty fenv S.empty t IntTy 4
            Nothing           -> pure []
  pure $ unlines $
    [ "int main(int argc, char **argv) {"
    , "    gib_ptx_init_once();"
    , "    int _gib_init = gib_init(argc, argv);"
    , "    (void)_gib_init;"
    , "    info_table_initialize();"
    , "    symbol_table_initialize();"
    ] ++ body ++
    [ "    int _gib_exit = gib_exit();"
    , "    return _gib_exit;"
    , "}"
    ]

--------------------------------------------------------------------------------
-- * Triv & Tail emission

emitTriv :: VEnv -> Triv -> String
emitTriv venv tr = case tr of
  VarTriv v      -> cidStr v
  IntTriv i      -> show i ++ "LL"
  CharTriv c     -> show c
  FloatTriv d    -> printf "%.9ef" d
  BoolTriv True  -> "true"
  BoolTriv False -> "false"
  TagTriv t      -> show t
  SymTriv s      -> show s
  ProdTriv []    -> "0"
  ProdTriv ts    ->
    let tys = map (typeOfTriv venv) ts
    in emitTy (ProdTy tys) ++ "{" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "}"
  ProjTriv i t   -> "(" ++ emitTriv venv t ++ ").field" ++ show i

ind :: Int -> String
ind n = replicate n ' '

emitTail :: Bool -> Bool -> VEnv -> FEnv -> S.Set Var -> Tail -> Ty -> Int -> PassM [String]
emitTail isDev isVoidLoop venv fenv sortFns tl retTy n = case tl of
  EndOfMain -> pure []

  RetValsT [] ->
    if isVoidLoop
    then pure (if isDev then [ind n ++ "return;"] else [])
    else pure [ind n ++ "return 0;"]

  RetValsT [tr] ->
    case retTy of
      ProdTy [] -> pure [ind n ++ "return 0;"]
      ProdTy [_] -> pure [ind n ++ "return (" ++ emitTy retTy ++ "){" ++ emitTriv venv tr ++ "};"]
      _ -> pure [ind n ++ "return " ++ emitTriv venv tr ++ ";"]

  RetValsT ts ->
    pure [ind n ++ "return (" ++ emitTy retTy ++ "){" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "};"]

  AssnValsT ls mb -> do
    let assns = [ ind n ++ cidStr vr ++ " = " ++ emitTriv venv tr ++ ";" | (vr, _ty, tr) <- ls ]
    case mb of
      Just bod -> do
        let venv' = M.fromList [(v, t) | (v, t, _) <- ls] `M.union` venv
        bod' <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
        pure (assns ++ bod')
      Nothing -> pure assns

  TailCall fn rnds ->
    let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
    in pure [ind n ++ "return " ++ cidStr fn ++ "(" ++ argsStr ++ ");"]

  Goto lbl ->
    pure [ind n ++ "goto " ++ cidStr lbl ++ ";"]

  ErrT s ->
    if isDev
    then pure [ind n ++ "gib_ptx_trap(" ++ show s ++ ");"]
    else pure [ind n ++ "printf(\"%s\\n\", " ++ show s ++ ");", ind n ++ "exit(1);"]

  IfT tst con els -> do
    c' <- emitTail isDev isVoidLoop venv fenv sortFns con retTy (n + 4)
    e' <- emitTail isDev isVoidLoop venv fenv sortFns els retTy (n + 4)
    pure $ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ c' ++
           [ind n ++ "} else {"] ++ e' ++ [ind n ++ "}"]

  LetTrivT (vr, rty, rhs) bod -> do
    let venv' = M.insert vr rty venv
    bod' <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    pure $ (ind n ++ emitTy rty ++ " " ++ cidStr vr ++ " = (" ++ emitTy rty ++ ")(" ++ emitTriv venv rhs ++ ");") : bod'

  LetArenaT vr bod -> do
    bod' <- emitTail isDev isVoidLoop venv fenv sortFns bod retTy n
    pure $ (ind n ++ "GibArena* " ++ cidStr vr ++ " = gib_alloc_arena();") : bod'

  LetAllocT lhs vals bod -> do
    let sTy = emitTy (ProdTy (map fst vals))
        venv' = M.insert lhs CursorTy venv
        allocLine = ind n ++ "GibPtr " ++ cidStr lhs ++ " = (GibPtr)gib_alloc(sizeof(" ++ sTy ++ "));"
        initLines =
          [ ind n ++ "((" ++ sTy ++ "*)" ++ cidStr lhs ++ ")->field" ++ show ix ++ " = " ++ emitTriv venv trv ++ ";"
          | (ix, (_t, trv)) <- zip [0 :: Int ..] vals ]
    bod' <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    pure (allocLine : initLines ++ bod')

  LetAvailT _ bod ->
    emitTail isDev isVoidLoop venv fenv sortFns bod retTy n

  LetUnpackT bs scrt bod -> do
    let sTy = emitTy (ProdTy (map snd bs))
        binds =
          [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = ((" ++ sTy ++ "*)" ++ cidStr scrt ++ ")->field" ++ show i ++ ";"
          | (i, (v, t)) <- zip [0 :: Int ..] bs ]
        venv' = M.fromList bs `M.union` venv
    bod' <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    pure (binds ++ bod')

  LetIfT bnds (e0, e1, e2) bod -> do
    let decls = [ ind n ++ emitTy t ++ " " ++ cidStr v ++ ";" | (v, t) <- bnds ]
        e1'   = rewriteReturns e1 bnds
        e2'   = rewriteReturns e2 bnds
        venv' = M.fromList bnds `M.union` venv
    e1Lines <- emitTail isDev isVoidLoop venv' fenv sortFns e1' retTy (n + 4)
    e2Lines <- emitTail isDev isVoidLoop venv' fenv sortFns e2' retTy (n + 4)
    bod'    <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    pure $ decls ++
           [ind n ++ "if (" ++ emitTriv venv e0 ++ ") {"] ++ e1Lines ++
           [ind n ++ "} else {"] ++ e2Lines ++ [ind n ++ "}"] ++ bod'

  LetTimedT flg bnds rhs bod -> do
    let decls = [ ind n ++ emitTy t ++ " " ++ cidStr v ++ ";" | (v, t) <- bnds ]
        rhs'  = rewriteReturns rhs bnds
        venv' = M.fromList bnds `M.union` venv
    rhsLines <- emitTail isDev isVoidLoop venv' fenv sortFns rhs' retTy (n + 4)
    bod'     <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    itertime  <- gensym "itertime"
    batchtime <- gensym "batchtime"
    selftimed <- gensym "selftimed"
    times     <- gensym "times"
    tmp       <- gensym "tmp"
    begn      <- gensym "begin"
    end       <- gensym "end"
    iters     <- gensym "iters"
    let timingLines =
          [ ind n ++ "GibVector* " ++ cidStr times ++ " = gib_vector_alloc(gib_get_iters_param(), sizeof(double));"
          , ind n ++ "struct timespec " ++ cidStr begn ++ ", " ++ cidStr end ++ ";"
          ] ++
          (if flg
           then [ ind n ++ "for (long long " ++ cidStr iters ++ " = 0; " ++ cidStr iters ++ " < gib_get_iters_param(); " ++ cidStr iters ++ "++) {"
                , ind (n+4) ++ "clock_gettime(CLOCK_MONOTONIC_RAW, &" ++ cidStr begn ++ ");"
                ] ++ rhsLines ++
                [ ind (n+4) ++ "clock_gettime(CLOCK_MONOTONIC_RAW, &" ++ cidStr end ++ ");"
                , ind (n+4) ++ "double " ++ cidStr itertime ++ " = gib_difftimespecs(&" ++ cidStr begn ++ ", &" ++ cidStr end ++ ");"
                , ind (n+4) ++ "printf(\"itertime: %lf\\n\", " ++ cidStr itertime ++ ");"
                , ind (n+4) ++ "gib_vector_inplace_update(" ++ cidStr times ++ ", " ++ cidStr iters ++ ", &" ++ cidStr itertime ++ ");"
                , ind n ++ "}"
                , ind n ++ "gib_vector_inplace_sort(" ++ cidStr times ++ ", gib_compare_doubles);"
                , ind n ++ "double *" ++ cidStr tmp ++ " = (double*)gib_vector_nth(" ++ cidStr times ++ ", gib_get_iters_param() / 2);"
                , ind n ++ "double " ++ cidStr selftimed ++ " = *" ++ cidStr tmp ++ ";"
                , ind n ++ "double " ++ cidStr batchtime ++ " = gib_sum_timing_array(" ++ cidStr times ++ ");"
                , ind n ++ "gib_print_timing_array(" ++ cidStr times ++ ");"
                , ind n ++ "gib_vector_free(" ++ cidStr times ++ ");"
                , ind n ++ "printf(\"ITERS: %ld\\n\", gib_get_iters_param());"
                , ind n ++ "printf(\"SIZE: %ld\\n\", gib_get_size_param());"
                , ind n ++ "printf(\"BATCHTIME: %e\\n\", " ++ cidStr batchtime ++ ");"
                , ind n ++ "printf(\"SELFTIMED: %e\\n\", " ++ cidStr selftimed ++ ");"
                ]
           else [ ind n ++ "clock_gettime(CLOCK_MONOTONIC_RAW, &" ++ cidStr begn ++ ");"
                , ind n ++ "{"
                ] ++ rhsLines ++
                [ ind n ++ "}"
                , ind n ++ "clock_gettime(CLOCK_MONOTONIC_RAW, &" ++ cidStr end ++ ");"
                , ind n ++ "double " ++ cidStr selftimed ++ " = gib_difftimespecs(&" ++ cidStr begn ++ ", &" ++ cidStr end ++ ");"
                , ind n ++ "gib_vector_free(" ++ cidStr times ++ ");"
                , ind n ++ "printf(\"SIZE: %ld\\n\", gib_get_size_param());"
                , ind n ++ "printf(\"SELFTIMED: %e\\n\", " ++ cidStr selftimed ++ ");"
                ])
    pure (decls ++ timingLines ++ bod')

  Switch lbl tr alts mbDef -> do
    let (casesList, defTail) = case mbDef of
          Just d  -> (normAlts alts, d)
          Nothing -> let xs = normAlts alts in (L.init xs, snd (last xs))
    caseLines <- concat <$> mapM (\(lblStr, t) -> do
      ls <- emitTail isDev isVoidLoop venv fenv sortFns t retTy (n + 8)
      pure $ [ind (n+4) ++ "case " ++ lblStr ++ ": {"] ++ ls ++ [ind (n+8) ++ "break;", ind (n+4) ++ "}"]
      ) casesList
    defLines <- emitTail isDev isVoidLoop venv fenv sortFns defTail retTy (n + 8)
    pure $ [ ind n ++ cidStr lbl ++ ": ;"
           , ind n ++ "switch (" ++ emitTriv venv tr ++ ") {"
           ] ++ caseLines ++
           [ ind (n+4) ++ "default: {" ] ++ defLines ++
           [ ind (n+8) ++ "break;", ind (n+4) ++ "}", ind n ++ "}" ]

  LetCallT _async bnds ratr rnds bod -> do
    let argsStr = L.intercalate ", " $
          if S.member ratr sortFns
          then map (\r -> "&" ++ emitTriv venv r) rnds
          else map (emitTriv venv) rnds
        callExpr = cidStr ratr ++ "(" ++ argsStr ++ ")"
        venv' = M.fromList bnds `M.union` venv
    pre <- case bnds of
      [] -> pure [ind n ++ callExpr ++ ";"]
      [(v, t)] ->
        let fnRetTy = snd (fenv M.! ratr)
        in case fnRetTy of
             ProdTy [_one] -> do
               tmp <- gensym "tmp_struct"
               pure [ ind n ++ emitTy fnRetTy ++ " " ++ cidStr tmp ++ " = " ++ callExpr ++ ";"
                    , ind n ++ emitTy t ++ " " ++ cidStr v ++ " = " ++ cidStr tmp ++ ".field0;" ]
             ProdTy [] ->
               pure [ ind n ++ emitTy fnRetTy ++ " " ++ cidStr v ++ " = " ++ callExpr ++ ";" ]
             _ ->
               pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = " ++ callExpr ++ ";" ]
      _ -> do
        tmp <- gensym "tmp_struct"
        let sTy = emitTy (ProdTy (map snd bnds))
            unpacks =
              [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = " ++ cidStr tmp ++ ".field" ++ show i ++ ";"
              | ((v, t), i) <- zip bnds [0 :: Int ..] ]
        pure $ (ind n ++ sTy ++ " " ++ cidStr tmp ++ " = " ++ callExpr ++ ";") : unpacks
    bod' <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    pure (pre ++ bod')

  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim isDev venv fenv sortFns bnds prm rnds n
    bod' <- emitTail isDev isVoidLoop venv' fenv sortFns bod retTy n
    pure (pre ++ bod')

normAlts :: Alts -> [(String, Tail)]
normAlts (TagAlts ls) = [ (tagStr t, tl) | (t, tl) <- ls ]
  where
    tagStr t
      | GL.indirectionAlt == t = "GIB_INDIRECTION_TAG"
      | GL.redirectionAlt == t = "GIB_REDIRECTION_TAG"
      | otherwise              = show t
normAlts (IntAlts ls) = [ (show i ++ "LL", tl) | (i, tl) <- ls ]

--------------------------------------------------------------------------------
-- * Primitive emission (byte-safe packed ops + device-safe vector/math ops)

emitPrim :: Bool -> VEnv -> FEnv -> S.Set Var -> [(Var, Ty)] -> Prim -> [Triv] -> Int -> PassM [String]
emitPrim _isDev venv _fenv _sortFns bnds prm rnds n =
  let binop op =
        let [(outV, outT)] = bnds
            [l, r] = rnds
        in pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = (" ++ emitTriv venv l ++ " " ++ op ++ " " ++ emitTriv venv r ++ ");"]
  in case prm of
    AddP   -> binop "+"
    SubP   -> binop "-"
    MulP   -> binop "*"
    DivP   -> binop "/"
    ModP   -> binop "%"
    EqP    -> binop "=="
    LtP    -> binop "<"
    GtP    -> binop ">"
    LtEqP  -> binop "<="
    GtEqP  -> binop ">="
    OrP    -> binop "||"
    AndP   -> binop "&&"
    EqSymP -> binop "=="

    ExpP -> let [(outV, outT)] = bnds; [l, r] = rnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = gib_ptx_expll(" ++ emitTriv venv l ++ ", " ++ emitTriv venv r ++ ");"]

    RandP -> let [(outV, outT)] = bnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = rand();"]

    FRandP -> let [(outV, outT)] = bnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = (GibFloat)rand() / (GibFloat)(RAND_MAX);"]

    FSqrtP -> let [(outV, outT)] = bnds; [a] = rnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = sqrtf(" ++ emitTriv venv a ++ ");"]

    FTanP -> let [(outV, outT)] = bnds; [a] = rnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = tanf(" ++ emitTriv venv a ++ ");"]

    FloatToIntP -> let [(outV, outT)] = bnds; [a] = rnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = (GibInt)(" ++ emitTriv venv a ++ ");"]

    IntToFloatP -> let [(outV, outT)] = bnds; [a] = rnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = (GibFloat)(" ++ emitTriv venv a ++ ");"]

    EqBenchProgP str -> let [(outV, outT)] = bnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = strcmp(" ++ show str ++ ", gib_read_bench_prog_param()) == 0;"]

    -- ---- Byte-safe packed reads & writes (safe on GPU AND CPU) ----
    WriteTag -> let [(outV, _)] = bnds; [t, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_ptx_write_tag(" ++ cidStr cur ++ ", " ++ emitTriv venv t ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + 1;" ]

    ReadTag -> let [(tagV, _), (curV, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ "GibPackedTag " ++ cidStr tagV ++ " = gib_ptx_read_tag(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + 1;" ]

    WriteScalar s -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds; fn = writeScalarFn s in
      pure [ ind n ++ fn ++ "(" ++ cidStr cur ++ ", " ++ emitTriv venv val ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy (scalarToTy s) ++ ");" ]

    ReadScalar s -> let [(valV, valTy), (curV, _)] = bnds; [VarTriv cur] = rnds; fn = readScalarFn s in
      pure [ ind n ++ emitTy valTy ++ " " ++ cidStr valV ++ " = " ++ fn ++ "(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy (scalarToTy s) ++ ");" ]

    ReadCursor -> let [(next, _), (afternext, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ "GibCursor " ++ cidStr next ++ " = gib_ptx_read_cursor(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr afternext ++ " = " ++ cidStr cur ++ " + 8;" ]

    WriteCursor -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_ptx_write_cursor(" ++ cidStr cur ++ ", " ++ emitTriv venv val ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + 8;" ]

    TagCursor -> do
      let [(taggedV, _)] = bnds; [VarTriv a, VarTriv b] = rnds
      off <- gensym "offset"
      pure [ ind n ++ "uint16_t " ++ cidStr off ++ " = (uint16_t)(" ++ cidStr b ++ " - " ++ cidStr a ++ ");"
           , ind n ++ "uintptr_t " ++ cidStr taggedV ++ " = GIB_STORE_TAG(" ++ cidStr a ++ ", " ++ cidStr off ++ ");" ]

    ReadTaggedCursor -> do
      let [(next, _), (afternext, _), (tag, _)] = bnds; [VarTriv cur] = rnds
      tg <- gensym "tagged_tmpcur"
      pure [ ind n ++ "uintptr_t " ++ cidStr tg ++ " = gib_ptx_read_tagged_cursor(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr next ++ " = (GibCursor)GIB_UNTAG(" ++ cidStr tg ++ ");"
           , ind n ++ "GibCursor " ++ cidStr afternext ++ " = " ++ cidStr cur ++ " + 8;"
           , ind n ++ "uint16_t " ++ cidStr tag ++ " = GIB_GET_TAG(" ++ cidStr tg ++ ");" ]

    WriteTaggedCursor -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_ptx_write_tagged_cursor(" ++ cidStr cur ++ ", (uintptr_t)(" ++ emitTriv venv val ++ "));"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + 8;" ]

    WriteVector -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "{ GibVector *_wv = " ++ emitTriv venv val ++ "; memcpy(" ++ cidStr cur ++ ", &_wv, sizeof(GibVector*)); }"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + sizeof(GibVector*);" ]

    ReadVector -> let [(valV, valTy), (curV, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ emitTy valTy ++ " " ++ cidStr valV ++ "; memcpy(&" ++ cidStr valV ++ ", " ++ cidStr cur ++ ", sizeof(" ++ emitTy valTy ++ "));"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy valTy ++ ");" ]

    WriteList -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "{ GibList *_wl = " ++ emitTriv venv val ++ "; memcpy(" ++ cidStr cur ++ ", &_wl, sizeof(GibList*)); }"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + sizeof(GibList*);" ]

    ReadList -> let [(valV, valTy), (curV, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ emitTy valTy ++ " " ++ cidStr valV ++ "; memcpy(&" ++ cidStr valV ++ ", " ++ cidStr cur ++ ", sizeof(" ++ emitTy valTy ++ "));"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy valTy ++ ");" ]

    -- ---- Regions & buffers ----
    NewBuffer mul -> let [(reg, _), (outV, _), (endV, _)] = bnds in
      pure [ ind n ++ "GibChunk " ++ cidStr reg ++ " = gib_alloc_region_on_heap(" ++ emitMul mul ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr reg ++ ".start;"
           , ind n ++ "GibCursor " ++ cidStr endV ++ " = " ++ cidStr reg ++ ".end;" ]

    NewParBuffer mul -> let [(reg, _), (outV, _), (endV, _)] = bnds in
      pure [ ind n ++ "GibChunk " ++ cidStr reg ++ " = gib_alloc_region_on_heap(" ++ emitMul mul ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr reg ++ ".start;"
           , ind n ++ "GibCursor " ++ cidStr endV ++ " = " ++ cidStr reg ++ ".end;" ]

    ScopedBuffer mul -> let [(outV, _)] = bnds in
      pure [ ind n ++ "GibCursor " ++ cidStr outV ++ " = (GibCursor)gib_alloc(" ++ emitMul mul ++ ");" ]

    ScopedParBuffer mul -> let [(outV, _)] = bnds in
      pure [ ind n ++ "GibCursor " ++ cidStr outV ++ " = (GibCursor)gib_alloc(" ++ emitMul mul ++ ");" ]

    EndOfBuffer{} -> pure []

    FreeBuffer ->
      let [_, _, VarTriv endr] = rnds in
      pure [ ind n ++ "gib_free_region(" ++ cidStr endr ++ ");" ]

    BoundsCheck ->
      let [IntTriv i, VarTriv bound, VarTriv cur] = rnds in
      pure [ ind n ++ "if ((" ++ cidStr cur ++ " + " ++ show i ++ ") > " ++ cidStr bound ++ ") { gib_grow_region(&" ++ cidStr cur ++ ", &" ++ cidStr bound ++ "); }" ]

    BoundsCheckVector ->
      let conds = [ "((" ++ cidStr cur ++ " + " ++ show i ++ ") > " ++ cidStr bound ++ ")"
                  | ProdTriv [IntTriv i, VarTriv bound, VarTriv cur] <- rnds ]
          grows = [ "gib_grow_region(&" ++ cidStr cur ++ ", &" ++ cidStr bound ++ ");"
                  | ProdTriv [_, VarTriv bound, VarTriv cur] <- rnds ]
      in pure [ ind n ++ "if (" ++ L.intercalate " || " conds ++ ") { " ++ unwords grows ++ " }" ]

    IndirectionBarrier tycon ->
      let [VarTriv a, VarTriv b, VarTriv c, VarTriv d] = rnds in
      pure [ ind n ++ "gib_indirection_barrier(" ++ cidStr a ++ ", " ++ cidStr b ++ ", " ++ cidStr c ++ ", " ++ cidStr d ++ ", " ++ tycon ++ "_T);" ]

    BumpArenaRefCount -> pure []

    SizeOfPacked -> let [(v, _)] = bnds; [VarTriv s, VarTriv e] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = (GibInt)(" ++ cidStr e ++ " - " ++ cidStr s ++ ");" ]

    SizeOfScalar -> let [(v, _)] = bnds; [tr] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = (GibInt)sizeof(" ++ emitTriv venv tr ++ ");" ]

    GetFirstWord -> let [(v, t)] = bnds; [ptr] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ "; memcpy(&" ++ cidStr v ++ ", " ++ emitTriv venv ptr ++ ", sizeof(" ++ emitTy t ++ "));" ]

    -- ---- Vectors (device-compatible via gib_ptx_vector_*) ----
    VAllocP elty -> let [(outV, _)] = bnds; [i] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_alloc(" ++ emitTriv venv i ++ ", sizeof(" ++ emitTy elty ++ "));" ]

    VFreeP _  -> let [v] = rnds in pure [ ind n ++ "gib_vector_free(" ++ emitTriv venv v ++ ");" ]
    VFree2P _ -> let [v] = rnds in pure [ ind n ++ "gib_free(" ++ emitTriv venv v ++ ");" ]

    VLengthP _ -> let [(v, _)] = bnds; [VarTriv ls] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = gib_ptx_vector_length(" ++ cidStr ls ++ ");" ]

    VNthP elty -> do
      let [(outV, _)] = bnds; [VarTriv ls, i] = rnds
      tmp <- gensym "vtmp"
      pure [ ind n ++ emitTy elty ++ " *" ++ cidStr tmp ++ " = (" ++ emitTy elty ++ "*)gib_ptx_vector_nth(" ++ cidStr ls ++ ", " ++ emitTriv venv i ++ ");"
           , ind n ++ emitTy elty ++ " " ++ cidStr outV ++ " = *" ++ cidStr tmp ++ ";" ]

    InplaceVUpdateP elty -> do
      let [(outV, _)] = bnds; [VarTriv ls, i, x] = rnds
      tmp <- gensym "vupd"
      pure [ ind n ++ emitTy elty ++ " " ++ cidStr tmp ++ " = " ++ emitTriv venv x ++ ";"
           , ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_ptx_vector_inplace_update(" ++ cidStr ls ++ ", " ++ emitTriv venv i ++ ", &" ++ cidStr tmp ++ ");" ]

    VSliceP _ -> let [(outV, _)] = bnds; [fr, to, VarTriv ls] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_slice(" ++ emitTriv venv fr ++ ", " ++ emitTriv venv to ++ ", " ++ cidStr ls ++ ");" ]

    VConcatP _ -> let [(outV, _)] = bnds; [ls] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_concat(" ++ emitTriv venv ls ++ ");" ]

    VSortP _ -> let [(outV, _)] = bnds; [VarTriv ls, VarTriv fn] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_sort(" ++ cidStr ls ++ ", " ++ cidStr fn ++ ");" ]

    InplaceVSortP _ -> let [(outV, _)] = bnds; [VarTriv ls, VarTriv fn] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_inplace_sort(" ++ cidStr ls ++ ", " ++ cidStr fn ++ ");" ]

    VMergeP _ -> let [(outV, _)] = bnds; [VarTriv a, VarTriv b] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_merge(" ++ cidStr a ++ ", " ++ cidStr b ++ ");" ]

    -- ---- Lists ----
    LLAllocP elty -> let [(outV, _)] = bnds in
      pure [ ind n ++ "GibList* " ++ cidStr outV ++ " = gib_list_alloc(sizeof(" ++ emitTy elty ++ "));" ]
    LLIsEmptyP _ -> let [(outV, t)] = bnds; [ls] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr outV ++ " = gib_list_is_empty(" ++ emitTriv venv ls ++ ");" ]
    LLConsP elty -> do
      let [(outV, _)] = bnds; [x, VarTriv ls] = rnds
      tmp <- gensym "lltmp"
      pure [ ind n ++ emitTy elty ++ " " ++ cidStr tmp ++ " = " ++ emitTriv venv x ++ ";"
           , ind n ++ "GibList* " ++ cidStr outV ++ " = gib_list_cons(&" ++ cidStr tmp ++ ", " ++ cidStr ls ++ ");" ]
    LLHeadP _ -> let [(outV, t)] = bnds; [ls] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr outV ++ " = *(" ++ emitTy t ++ "*)gib_list_head(" ++ emitTriv venv ls ++ ");" ]
    LLTailP _ -> let [(outV, t)] = bnds; [ls] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr outV ++ " = gib_list_tail(" ++ emitTriv venv ls ++ ");" ]
    LLFreeP _ -> let [ls] = rnds in pure [ ind n ++ "gib_list_free(" ++ emitTriv venv ls ++ ");" ]
    LLFree2P _ -> let [ls] = rnds in pure [ ind n ++ "gib_free(" ++ emitTriv venv ls ++ ");" ]
    LLCopyP _ -> let [(outV, t)] = bnds; [ls] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr outV ++ " = gib_list_copy(" ++ emitTriv venv ls ++ ");" ]

    -- ---- Printing & runtime params ----
    SizeParam -> let [(v, _)] = bnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = gib_get_size_param();" ]

    GetNumProcessors -> let [(v, _)] = bnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = 1;" ]

    PrintInt -> let [a] = rnds in
      emitPrint bnds ("printf(\"%ld\", (long)(" ++ emitTriv venv a ++ "))") n
    PrintChar -> let [a] = rnds in
      emitPrint bnds ("printf(\"%c\", " ++ emitTriv venv a ++ ")") n
    PrintFloat -> let [a] = rnds in
      emitPrint bnds ("printf(\"%.2f\", (double)(" ++ emitTriv venv a ++ "))") n
    PrintBool -> let [a] = rnds in
      emitPrint bnds ("printf(\"%d\", (int)(" ++ emitTriv venv a ++ "))") n
    PrintSym -> let [a] = rnds in
      emitPrint bnds ("gib_print_symbol(" ++ emitTriv venv a ++ ")") n
    PrintString s ->
      pure [ ind n ++ "printf(" ++ show s ++ ");" ]

    Gensym -> let [(v, _)] = bnds in
      pure [ ind n ++ "GibSym " ++ cidStr v ++ " = gib_gensym();" ]
    FreeSymTable -> pure [ ind n ++ "gib_free_symtable();" ]

    ParSync -> pure []
    GetCilkWorkerNum -> let [(v, _)] = bnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = 0;" ]
    IsBig -> let [(v, _)] = bnds in
      pure [ ind n ++ "GibBool " ++ cidStr v ++ " = false;" ]

    -- ---- Dicts / sets / hashes ----
    DictEmptyP _ -> let [(v, t)] = bnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = 0;" ]
    DictInsertP _ -> let [(v, t)] = bnds; [VarTriv ar, VarTriv d, k, val] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_dict_insert_ptr(" ++ cidStr ar ++ ", " ++ cidStr d ++ ", " ++ emitTriv venv k ++ ", " ++ emitTriv venv val ++ ");" ]
    DictLookupP _ -> let [(v, t)] = bnds; [VarTriv d, k] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_dict_lookup_ptr(" ++ cidStr d ++ ", " ++ emitTriv venv k ++ ");" ]

    SymSetEmpty -> let [(v, t)] = bnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_empty_set();" ]
    SymSetInsert -> let [(v, t)] = bnds; [VarTriv s, val] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_insert_set(" ++ cidStr s ++ ", " ++ emitTriv venv val ++ ");" ]
    SymSetContains -> let [(v, t)] = bnds; [VarTriv s, val] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_contains_set(" ++ cidStr s ++ ", " ++ emitTriv venv val ++ ");" ]

    SymHashEmpty -> let [(v, t)] = bnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_empty_hash();" ]
    SymHashInsert -> let [(v, t)] = bnds; [VarTriv h, k, val] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_insert_hash(" ++ cidStr h ++ ", " ++ emitTriv venv k ++ ", " ++ emitTriv venv val ++ ");" ]
    SymHashLookup -> let [(v, t)] = bnds; [VarTriv h, k] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_lookup_hash(" ++ cidStr h ++ ", " ++ emitTriv venv k ++ ");" ]
    SymHashContains -> let [(v, t)] = bnds; [VarTriv h, k] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_contains_hash(" ++ cidStr h ++ ", " ++ emitTriv venv k ++ ");" ]

    IntHashEmpty -> let [(v, t)] = bnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_empty_hash();" ]
    IntHashInsert -> let [(v, t)] = bnds; [VarTriv h, k, val] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_insert_hash(" ++ cidStr h ++ ", " ++ emitTriv venv k ++ ", " ++ emitTriv venv val ++ ");" ]
    IntHashLookup -> let [(v, t)] = bnds; [VarTriv h, k] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = gib_lookup_hash(" ++ cidStr h ++ ", " ++ emitTriv venv k ++ ");" ]

    ReadArrayFile mfile ty -> emitReadArrayFile bnds mfile ty n

    ReadPackedFile mfile _tyc -> do
      let [(outV, _)] = bnds
          fname = case mfile of
                    Just f  -> show f
                    Nothing -> "gib_read_benchfile_param()"
          mmapSize = cidStr (varAppend outV "_size")
      fdV <- gensym "fd"
      stV <- gensym "st"
      rawV <- gensym "raw"
      pure [ ind n ++ "int " ++ cidStr fdV ++ " = open(" ++ fname ++ ", O_RDONLY);"
           , ind n ++ "if (" ++ cidStr fdV ++ " == -1) { fprintf(stderr, \"open failed\\n\"); abort(); }"
           , ind n ++ "struct stat " ++ cidStr stV ++ "; fstat(" ++ cidStr fdV ++ ", &" ++ cidStr stV ++ ");"
           , ind n ++ "GibInt " ++ mmapSize ++ " = " ++ cidStr stV ++ ".st_size;"
           , ind n ++ "GibCursor " ++ cidStr rawV ++ " = (GibCursor)mmap(0, " ++ cidStr stV ++ ".st_size, PROT_READ, MAP_PRIVATE, " ++ cidStr fdV ++ ", 0);"
           , ind n ++ "if (" ++ cidStr rawV ++ " == MAP_FAILED) { fprintf(stderr, \"mmap failed\\n\"); abort(); }"
           -- Copy into UVM-backed buffer so GPU kernels can directly traverse it!
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = (GibCursor)gib_alloc(" ++ mmapSize ++ ");"
           , ind n ++ "memcpy(" ++ cidStr outV ++ ", " ++ cidStr rawV ++ ", " ++ mmapSize ++ ");"
           , ind n ++ "munmap(" ++ cidStr rawV ++ ", " ++ mmapSize ++ "); close(" ++ cidStr fdV ++ ");"
           ]

    MMapFileSize v -> let [(outV, _)] = bnds in
      pure [ ind n ++ "GibInt " ++ cidStr outV ++ " = " ++ cidStr (varAppend v "_size") ++ ";" ]

    MakeCursorArray -> do
      let [(outV, outT)] = bnds
          sz = length rnds
          initList = L.intercalate ", " (map (emitTriv venv) rnds)
      tmp <- gensym "arr_tmp"
      pure [ ind n ++ "GibCursor " ++ cidStr tmp ++ "[" ++ show sz ++ "] = { " ++ initList ++ " };"
           , ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = gib_array_alloc(" ++ cidStr tmp ++ ", " ++ show sz ++ ");" ]

    IndexCursorArray -> let [(outV, outT)] = bnds; [ptr, idx] = rnds in
      pure [ ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = (" ++ emitTriv venv ptr ++ ")[" ++ emitTriv venv idx ++ "];" ]

    CastPtr -> let [(outV, outT)] = bnds; [ptr] = rnds in
      pure [ ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = (" ++ emitTy outT ++ ")(" ++ emitTriv venv ptr ++ ");" ]

    oth -> error $ "CodegenCUDA: unhandled primitive: " ++ show oth

emitPrint :: [(Var, Ty)] -> String -> Int -> PassM [String]
emitPrint [] call n = pure [ind n ++ call ++ ";"]
emitPrint [(v, t)] call n = pure [ind n ++ emitTy t ++ " " ++ cidStr v ++ " = " ++ call ++ ";"]
emitPrint bnds _ _ = error $ "CodegenCUDA: unexpected print bindings: " ++ show bnds

readScalarFn :: Scalar -> String
readScalarFn IntS   = "gib_ptx_read_int"
readScalarFn FloatS = "gib_ptx_read_float"
readScalarFn CharS  = "gib_ptx_read_char"
readScalarFn BoolS  = "gib_ptx_read_bool"
readScalarFn SymS   = "gib_ptx_read_sym"

writeScalarFn :: Scalar -> String
writeScalarFn IntS   = "gib_ptx_write_int"
writeScalarFn FloatS = "gib_ptx_write_float"
writeScalarFn CharS  = "gib_ptx_write_char"
writeScalarFn BoolS  = "gib_ptx_write_bool"
writeScalarFn SymS   = "gib_ptx_write_sym"

emitMul :: Multiplicity -> String
emitMul BigInfinite = "gib_get_biginf_init_chunk_size()"
emitMul Infinite    = "gib_get_inf_init_chunk_size()"
emitMul (Bounded i) = show (i + 18)

emitReadArrayFile :: [(Var, Ty)] -> Maybe (FilePath, Int) -> Ty -> Int -> PassM [String]
emitReadArrayFile [(outV, _)] mfile ty n = do
  let fmtOf IntTy   = "%ld"
      fmtOf FloatTy = "%f"
      fmtOf CharTy  = "%c"
      fmtOf t       = error $ "CodegenCUDA ReadArrayFile: unsupported type " ++ sdoc t
  elemV <- gensym "arr_elem"
  fpV   <- gensym "fp"
  lineV <- gensym "line"
  lenV  <- gensym "len"
  rdV   <- gensym "rd"
  iV    <- gensym "i"
  (tmps, fmts, assns, decls) <- case ty of
    ProdTy tys -> do
      vs <- mapM (\_ -> gensym "tmp") tys
      let ds = [ ind n ++ emitTy t ++ " " ++ cidStr v ++ ";" | (v, t) <- zip vs tys ]
          fs = map fmtOf tys
          as = [ ind (n+4) ++ cidStr elemV ++ ".field" ++ show idx ++ " = " ++ cidStr v ++ ";"
               | (v, idx) <- zip vs [0 :: Int ..] ]
      pure (vs, fs, as, ds)
    _ -> do
      v <- gensym "tmp"
      pure ([v], [fmtOf ty], [ind (n+4) ++ cidStr elemV ++ " = " ++ cidStr v ++ ";"],
            [ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";"])
  let (fname, flen) = case mfile of
        Just (f, l) -> (show f, show l)
        Nothing     -> ("gib_read_arrayfile_param()", "gib_read_arrayfile_length_param()")
      scanArgs = L.intercalate ", " (map (\v -> "&" ++ cidStr v) tmps)
  pure $
    [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_alloc(" ++ flen ++ ", sizeof(" ++ emitTy ty ++ "));"
    , ind n ++ emitTy ty ++ " " ++ cidStr elemV ++ ";"
    , ind n ++ "FILE *" ++ cidStr fpV ++ " = fopen(" ++ fname ++ ", \"r\");"
    , ind n ++ "if (" ++ cidStr fpV ++ " == NULL) { fprintf(stderr, \"fopen failed\\n\"); abort(); }"
    , ind n ++ "char *" ++ cidStr lineV ++ " = NULL; size_t " ++ cidStr lenV ++ " = 0; ssize_t " ++ cidStr rdV ++ ";"
    ] ++ decls ++
    [ ind n ++ "GibInt " ++ cidStr iV ++ " = 0;"
    , ind n ++ "while ((" ++ cidStr rdV ++ " = getline(&" ++ cidStr lineV ++ ", &" ++ cidStr lenV ++ ", " ++ cidStr fpV ++ ")) != -1 && " ++ cidStr iV ++ " < (GibInt)(" ++ flen ++ ")) {"
    , ind (n+4) ++ "int _gib_scan = sscanf(" ++ cidStr lineV ++ ", " ++ show (L.intercalate " " fmts) ++ ", " ++ scanArgs ++ "); (void)_gib_scan;"
    ] ++ assns ++
    [ ind (n+4) ++ "gib_vector_inplace_update(" ++ cidStr outV ++ ", " ++ cidStr iV ++ ", &" ++ cidStr elemV ++ ");"
    , ind (n+4) ++ cidStr iV ++ "++;"
    , ind n ++ "}"
    , ind n ++ "free(" ++ cidStr lineV ++ "); fclose(" ++ cidStr fpV ++ ");"
    ]
emitReadArrayFile bnds _ _ _ = error $ "CodegenCUDA ReadArrayFile: unexpected bindings " ++ show bnds

--------------------------------------------------------------------------------
-- * Direct L4 -> Raw NVIDIA PTX 7.8 GPU Assembly Emitter (Zero nvcc!)
--------------------------------------------------------------------------------

data PtxRegTy = PtxU64 | PtxU32 | PtxF32
  deriving (Eq, Show)

ptxRegDeclTy :: PtxRegTy -> String
ptxRegDeclTy PtxU64 = ".u64"
ptxRegDeclTy PtxU32 = ".u32"
ptxRegDeclTy PtxF32 = ".f32"

tyToPtxReg :: Ty -> PtxRegTy
tyToPtxReg FloatTy     = PtxF32
tyToPtxReg BoolTy      = PtxU32
tyToPtxReg CharTy      = PtxU32
tyToPtxReg TagTyPacked = PtxU32
tyToPtxReg TagTyBoxed  = PtxU32
tyToPtxReg _           = PtxU64

data PtxSt = PtxSt
  { ptxRdN  :: !Int
  , ptxRN   :: !Int
  , ptxFN   :: !Int
  , ptxPN   :: !Int
  , ptxLblN :: !Int
  , ptxCode :: [String]
  }

type PtxM a = State PtxSt a

initPtxSt :: PtxSt
initPtxSt = PtxSt 1 1 1 1 0 []

emitPtx :: String -> PtxM ()
emitPtx s = modify' (\st -> st { ptxCode = s : ptxCode st })

freshReg :: PtxRegTy -> PtxM String
freshReg PtxU64 = do
  n <- gets ptxRdN
  modify' (\st -> st { ptxRdN = n + 1 })
  pure ("%rd" ++ show n)
freshReg PtxU32 = do
  n <- gets ptxRN
  modify' (\st -> st { ptxRN = n + 1 })
  pure ("%r" ++ show n)
freshReg PtxF32 = do
  n <- gets ptxFN
  modify' (\st -> st { ptxFN = n + 1 })
  pure ("%f" ++ show n)

freshPred :: PtxM String
freshPred = do
  n <- gets ptxPN
  modify' (\st -> st { ptxPN = n + 1 })
  pure ("%p" ++ show n)

freshLbl :: String -> PtxM String
freshLbl pfx = do
  n <- gets ptxLblN
  modify' (\st -> st { ptxLblN = n + 1 })
  pure ("$L_" ++ pfx ++ "_" ++ show n)

type PtxEnv = M.Map Var (String, PtxRegTy, Ty)

-- | Collect all helper functions transitively called from a Tail.
collectCalledFns :: M.Map Var FunDecl -> Tail -> [FunDecl]
collectCalledFns funMap rootTail =
  let step visited [] = visited
      step visited (f:fs)
        | S.member f visited = step visited fs
        | otherwise =
            let visited' = S.insert f visited
                callees = case M.lookup f funMap of
                            Just fd -> tailCalls (funBody fd)
                            Nothing -> []
            in step visited' (callees ++ fs)
      allNames = S.toList (step S.empty (tailCalls rootTail))
  in mapMaybe (`M.lookup` funMap) allNames
  where
    tailCalls tl = case tl of
      LetCallT _ _ r _ b    -> r : tailCalls b
      TailCall r _          -> [r]
      LetPrimCallT _ _ _ b  -> tailCalls b
      LetTrivT _ b          -> tailCalls b
      LetIfT _ (_, a, c) b  -> tailCalls a ++ tailCalls c ++ tailCalls b
      LetUnpackT _ _ b      -> tailCalls b
      LetAllocT _ _ b       -> tailCalls b
      LetAvailT _ b         -> tailCalls b
      IfT _ a b             -> tailCalls a ++ tailCalls b
      LetTimedT _ _ t b     -> tailCalls t ++ tailCalls b
      Switch _ _ alts mb    -> altCalls alts ++ maybe [] tailCalls mb
      LetArenaT _ b         -> tailCalls b
      AssnValsT _ mb        -> maybe [] tailCalls mb
      _                     -> []
    altCalls (TagAlts xs) = concatMap (tailCalls . snd) xs
    altCalls (IntAlts xs) = concatMap (tailCalls . snd) xs

ptxHasSelfTailCall :: Var -> Tail -> Bool
ptxHasSelfTailCall fn = go
  where
    go tl = case tl of
      TailCall r _ -> r == fn
      LetCallT False bnds r _ (RetValsT retTrivs)
        | r == fn && map (VarTriv . fst) bnds == retTrivs -> True
      LetCallT _ _ _ _ b    -> go b
      LetPrimCallT _ _ _ b  -> go b
      LetTrivT _ b          -> go b
      LetIfT _ (_, a, c) b  -> go a || go c || go b
      LetUnpackT _ _ b      -> go b
      LetAllocT _ _ b       -> go b
      LetAvailT _ b         -> go b
      IfT _ a b             -> go a || go b
      LetTimedT _ _ t b     -> go t || go b
      Switch _ _ alts mb    -> anyAlts alts || maybe False go mb
      LetArenaT _ b         -> go b
      AssnValsT _ mb        -> maybe False go mb
      _                     -> False
    anyAlts (TagAlts ls) = any (go . snd) ls
    anyAlts (IntAlts ls) = any (go . snd) ls

-- | Emit a complete PTX 7.8 module containing all helper .func definitions
-- and the .visible .entry kernel for a detected vector loop.
emitPtxKernelModule :: FEnv -> M.Map Var FunDecl -> S.Set Var -> Var -> [(Var, Ty)] -> VectorLoopSpec -> String
emitPtxKernelModule fenv funMap _devFns nam args vls =
  let helpers = filter (\fd -> funName fd /= nam) (collectCalledFns funMap (vlsStepTail vls))
      helperStrs = map (emitPtxHelperFn fenv funMap) helpers
      entryStr   = emitPtxEntryKernel fenv funMap nam args vls
  in unlines $
       [ ".version 7.8"
       , ".target sm_80"
       , ".address_size 64"
       , ""
       ] ++ helperStrs ++ [entryStr]

pickTreeCursor :: [(Var, Ty)] -> Maybe Var
pickTreeCursor args =
  case [ v | (v, CursorTy) <- args, not ("end_" `L.isPrefixOf` fromVar v) ] of
    (v:_) -> Just v
    []    -> Nothing

emitPtxSmemPreload :: String -> String -> PtxM String
emitPtxSmemPreload rdBase rdLen = do
  rdSptr   <- freshReg PtxU64
  rTid     <- freshReg PtxU32
  rNtd     <- freshReg PtxU32
  rOff32   <- freshReg PtxU32
  rStr32   <- freshReg PtxU32
  rdOff    <- freshReg PtxU64
  rdStr    <- freshReg PtxU64
  rdG      <- freshReg PtxU64
  rdS      <- freshReg PtxU64
  r0       <- freshReg PtxU32
  r1       <- freshReg PtxU32
  r2       <- freshReg PtxU32
  r3       <- freshReg PtxU32
  pDone    <- freshPred
  lLoop    <- freshLbl "smem_load"
  lDone    <- freshLbl "smem_done"
  emitPtx ("    cvta.shared.u64 " ++ rdSptr ++ ", _s_tree;")
  emitPtx ("    mov.u32 " ++ rTid ++ ", %tid.x;")
  emitPtx ("    mov.u32 " ++ rNtd ++ ", %ntid.x;")
  emitPtx ("    shl.b32 " ++ rOff32 ++ ", " ++ rTid ++ ", 4;")
  emitPtx ("    shl.b32 " ++ rStr32 ++ ", " ++ rNtd ++ ", 4;")
  emitPtx ("    cvt.u64.u32 " ++ rdOff ++ ", " ++ rOff32 ++ ";")
  emitPtx ("    cvt.u64.u32 " ++ rdStr ++ ", " ++ rStr32 ++ ";")
  emitPtx (lLoop ++ ":")
  emitPtx ("    setp.ge.u64 " ++ pDone ++ ", " ++ rdOff ++ ", " ++ rdLen ++ ";")
  emitPtx ("    @" ++ pDone ++ " bra " ++ lDone ++ ";")
  emitPtx ("    add.u64 " ++ rdG ++ ", " ++ rdBase ++ ", " ++ rdOff ++ ";")
  emitPtx ("    add.u64 " ++ rdS ++ ", " ++ rdSptr ++ ", " ++ rdOff ++ ";")
  emitPtx ("    ld.global.nc.v4.u32 {" ++ r0 ++ ", " ++ r1 ++ ", " ++ r2 ++ ", " ++ r3 ++ "}, [" ++ rdG ++ "];")
  emitPtx ("    st.v4.u32 [" ++ rdS ++ "], {" ++ r0 ++ ", " ++ r1 ++ ", " ++ r2 ++ ", " ++ r3 ++ "};")
  emitPtx ("    add.u64 " ++ rdOff ++ ", " ++ rdOff ++ ", " ++ rdStr ++ ";")
  emitPtx ("    bra " ++ lLoop ++ ";")
  emitPtx (lDone ++ ":")
  emitPtx "    bar.sync 0;"
  pure rdSptr

emitPtxSmemResolve :: PtxEnv -> String -> Int -> PtxM (String, Bool)
emitPtxSmemResolve env curReg nBytes =
  case (M.lookup (toVar "_gib_sbase") env, M.lookup (toVar "_gib_slen") env, M.lookup (toVar "_gib_sptr") env) of
    (Just (rBase, _, _), Just (rLen, _, _), Just (rPtr, _, _)) -> do
      rdOff <- freshReg PtxU64
      rdEnd <- freshReg PtxU64
      rdSm  <- freshReg PtxU64
      rdQ   <- freshReg PtxU64
      pHit  <- freshPred
      emitPtx ("    sub.u64 " ++ rdOff ++ ", " ++ curReg ++ ", " ++ rBase ++ ";")
      emitPtx ("    add.u64 " ++ rdEnd ++ ", " ++ rdOff ++ ", " ++ show nBytes ++ ";")
      emitPtx ("    setp.le.u64 " ++ pHit ++ ", " ++ rdEnd ++ ", " ++ rLen ++ ";")
      emitPtx ("    add.u64 " ++ rdSm ++ ", " ++ rPtr ++ ", " ++ rdOff ++ ";")
      emitPtx ("    selp.u64 " ++ rdQ ++ ", " ++ rdSm ++ ", " ++ curReg ++ ", " ++ pHit ++ ";")
      pure (rdQ, True)
    _ -> pure (curReg, False)

ptxRetTys :: Ty -> [Ty]
ptxRetTys (ProdTy ts) = ts
ptxRetTys t           = [t]

emitPtxHelperFn :: FEnv -> M.Map Var FunDecl -> FunDecl -> String
emitPtxHelperFn fenv funMap (FunDecl fn args retTy tal _) =
  let rTys = ptxRetTys retTy
      retDecl = case rTys of
        [] -> ""
        ts -> "(" ++ L.intercalate ", "
                [ ".reg " ++ ptxRegDeclTy (tyToPtxReg t) ++ " %ret_" ++ show i
                | (t, i) <- zip ts [0 :: Int ..] ] ++ ") "
      argDecl = L.intercalate ", " $
        [ ".reg " ++ ptxRegDeclTy (tyToPtxReg t) ++ " %arg_" ++ show i
        | ((_, t), i) <- zip args [0 :: Int ..] ]
        ++ [".reg .u64 %s_base", ".reg .u64 %s_len", ".reg .u64 %s_ptr"]
      useTco = ptxHasSelfTailCall fn tal
      ((), st) = runState (do
        -- Copy incoming arg registers into mutable local virtual registers (needed for TCO!)
        pRegs <- mapM (\((_, t), i) -> do
          let rt = tyToPtxReg t
          r <- freshReg rt
          emitPtx ("    mov" ++ ptxRegDeclTy rt ++ " " ++ r ++ ", %arg_" ++ show i ++ ";")
          pure (r, rt, t)) (zip args [0 :: Int ..])
        rSb <- freshReg PtxU64
        rSl <- freshReg PtxU64
        rSp <- freshReg PtxU64
        emitPtx ("    mov.u64 " ++ rSb ++ ", %s_base;")
        emitPtx ("    mov.u64 " ++ rSl ++ ", %s_len;")
        emitPtx ("    mov.u64 " ++ rSp ++ ", %s_ptr;")
        let env0 = M.insert (toVar "_gib_sbase") (rSb, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_slen")  (rSl, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_sptr")  (rSp, PtxU64, IntTy)
                 $ M.fromList (zip (map fst args) pRegs)
            tcoInfo = if useTco then Just (fn, "$L_tco_loop", zip (map fst args) pRegs) else Nothing
        when useTco (emitPtx "$L_tco_loop:")
        emitPtxTail fenv funMap "" tcoInfo PtxRetFunc env0 tal rTys
        ) initPtxSt
      regDecls =
        [ "    .reg .u64 %rd<" ++ show (ptxRdN st) ++ ">;"
        , "    .reg .u32 %r<"  ++ show (ptxRN  st) ++ ">;"
        , "    .reg .f32 %f<"  ++ show (ptxFN  st) ++ ">;"
        , "    .reg .pred %p<" ++ show (ptxPN  st) ++ ">;"
        ]
  in unlines $
       [ ".func " ++ retDecl ++ cidStr fn ++ "(" ++ argDecl ++ ") {" ]
       ++ regDecls ++ reverse (ptxCode st) ++
       [ "}", "" ]

-- | Hoist loop-invariant GibVector descriptors (base = data + lower * elt_size,
-- elt_size) into persistent PTX registers at kernel entry so inner loops emit
-- zero descriptor loads per element.
hoistPtxVecDescs :: [(Var, Ty)] -> PtxEnv -> PtxM PtxEnv
hoistPtxVecDescs [] env = pure env
hoistPtxVecDescs ((v, VectorTy _):rest) env = do
  let (rVec, _, _) = env M.! v
  rLo   <- freshReg PtxU64
  rEs   <- freshReg PtxU64
  rDp   <- freshReg PtxU64
  rBase <- freshReg PtxU64
  emitPtx ("    ld.global.nc.s64 " ++ rLo ++ ", [" ++ rVec ++ "+0];")
  emitPtx ("    ld.global.nc.u64 " ++ rEs ++ ", [" ++ rVec ++ "+16];")
  emitPtx ("    ld.global.nc.u64 " ++ rDp ++ ", [" ++ rVec ++ "+24];")
  emitPtx ("    mad.lo.u64 " ++ rBase ++ ", " ++ rLo ++ ", " ++ rEs ++ ", " ++ rDp ++ ";")
  let env' = M.insert (varAppend v "_vbase") (rBase, PtxU64, IntTy)
           $ M.insert (varAppend v "_ves")   (rEs,   PtxU64, IntTy) env
  hoistPtxVecDescs rest env'
hoistPtxVecDescs (_:rest) env = hoistPtxVecDescs rest env

emitPtxEntryKernel :: FEnv -> M.Map Var FunDecl -> Var -> [(Var, Ty)] -> VectorLoopSpec -> String
emitPtxEntryKernel fenv funMap nam args vls =
  let kName = cidStr nam ++ "_ptx_kernel"
      mTree = pickTreeCursor args
      hasTree = case mTree of Just _ -> True; Nothing -> False
      paramDecls = L.intercalate ", " $
        [ ".param " ++ ptxRegDeclTy (tyToPtxReg t) ++ " _p_" ++ show i
        | ((_, t), i) <- zip args [0 :: Int ..] ]
        ++ [".param .u64 _p_smem_len" | hasTree]
      ((), st) = runState (do
        pRegs <- mapM (\((v, t), i) -> do
          let rt = tyToPtxReg t
          r <- freshReg rt
          emitPtx ("    ld.param" ++ ptxRegDeclTy rt ++ " " ++ r ++ ", [_p_" ++ show i ++ "];")
          pure (v, (r, rt, t))) (zip args [0 :: Int ..])
        env0 <- hoistPtxVecDescs args (M.fromList pRegs)
        let (startReg, _, _) = env0 M.! vlsIdxParam vls
            (endReg, _, _)   = env0 M.! vlsEndParam vls
        envS <- case mTree of
          Just tc -> do
            let (tReg, _, _) = env0 M.! tc
            rSlen <- freshReg PtxU64
            emitPtx ("    ld.param.u64 " ++ rSlen ++ ", [_p_smem_len];")
            rSptr <- emitPtxSmemPreload tReg rSlen
            pure (M.insert (toVar "_gib_sbase") (tReg, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_slen") (rSlen, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_sptr") (rSptr, PtxU64, IntTy) env0)
          Nothing -> do
            rZ <- freshReg PtxU64
            emitPtx ("    mov.u64 " ++ rZ ++ ", 0;")
            pure (M.insert (toVar "_gib_sbase") (rZ, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_slen") (rZ, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_sptr") (rZ, PtxU64, IntTy) env0)
        -- idx = start_idx + ctaid.x * ntid.x + tid.x
        rCta <- freshReg PtxU32
        rNtd <- freshReg PtxU32
        rTid <- freshReg PtxU32
        rLin <- freshReg PtxU32
        rdLin <- freshReg PtxU64
        rdIdx <- freshReg PtxU64
        pOob  <- freshPred
        emitPtx ("    mov.u32 " ++ rCta ++ ", %ctaid.x;")
        emitPtx ("    mov.u32 " ++ rNtd ++ ", %ntid.x;")
        emitPtx ("    mov.u32 " ++ rTid ++ ", %tid.x;")
        emitPtx ("    mad.lo.u32 " ++ rLin ++ ", " ++ rCta ++ ", " ++ rNtd ++ ", " ++ rTid ++ ";")
        emitPtx ("    cvt.u64.u32 " ++ rdLin ++ ", " ++ rLin ++ ";")
        emitPtx ("    add.s64 " ++ rdIdx ++ ", " ++ startReg ++ ", " ++ rdLin ++ ";")
        emitPtx ("    setp.ge.s64 " ++ pOob ++ ", " ++ rdIdx ++ ", " ++ endReg ++ ";")
        emitPtx ("    @" ++ pOob ++ " bra $L_kernel_exit;")
        let env1 = M.insert (vlsIdxParam vls) (rdIdx, PtxU64, IntTy) envS
        emitPtxTail fenv funMap "" Nothing PtxRetExit env1 (vlsStepTail vls) []
        emitPtx "$L_kernel_exit:"
        emitPtx "    ret;"
        ) initPtxSt
      smemDecl = ["    .shared .align 16 .b8 _s_tree[49088];" | hasTree]
      regDecls = smemDecl ++
        [ "    .reg .u64 %rd<" ++ show (ptxRdN st) ++ ">;"
        , "    .reg .u32 %r<"  ++ show (ptxRN  st) ++ ">;"
        , "    .reg .f32 %f<"  ++ show (ptxFN  st) ++ ">;"
        , "    .reg .pred %p<" ++ show (ptxPN  st) ++ ">;"
        ]
  in unlines $
       [ ".visible .entry " ++ kName ++ "(" ++ paramDecls ++ ") {" ]
       ++ regDecls ++ reverse (ptxCode st) ++
       [ "}", "" ]

ptxFloatHex :: Double -> String
ptxFloatHex d =
  let w = castFloatToWord32 (realToFrac d :: Float)
  in printf "0f%08X" w

loadPtxTriv :: PtxEnv -> Triv -> PtxM (String, PtxRegTy, Ty)
loadPtxTriv env tr = case tr of
  VarTriv v ->
    case M.lookup v env of
      Just x  -> pure x
      Nothing -> error ("CodegenPTX: unbound variable in PTX: " ++ show v)
  IntTriv i -> do
    r <- freshReg PtxU64
    emitPtx ("    mov.s64 " ++ r ++ ", " ++ show i ++ ";")
    pure (r, PtxU64, IntTy)
  FloatTriv d -> do
    r <- freshReg PtxF32
    emitPtx ("    mov.f32 " ++ r ++ ", " ++ ptxFloatHex d ++ ";")
    pure (r, PtxF32, FloatTy)
  TagTriv t -> do
    r <- freshReg PtxU32
    emitPtx ("    mov.u32 " ++ r ++ ", " ++ show t ++ ";")
    pure (r, PtxU32, TagTyPacked)
  SymTriv i -> do
    r <- freshReg PtxU64
    emitPtx ("    mov.u64 " ++ r ++ ", " ++ show i ++ ";")
    pure (r, PtxU64, SymTy)
  other -> error ("CodegenPTX: unsupported Triv in PTX: " ++ show other)

-- | Emit unaligned byte-safe 64-bit little-endian read in PTX (shared-aware).
emitPtxReadU64Bytes :: PtxEnv -> String -> PtxM String
emitPtxReadU64Bytes env curReg = do
  (qReg, useGen) <- emitPtxSmemResolve env curReg 8
  let ldOp = if useGen then "ld.u8 " else "ld.global.nc.u8 "
  acc <- freshReg PtxU64
  tmp <- freshReg PtxU64
  emitPtx ("    " ++ ldOp ++ acc ++ ", [" ++ qReg ++ "+0];")
  forM_ [1..7 :: Int] $ \i -> do
    emitPtx ("    " ++ ldOp ++ tmp ++ ", [" ++ qReg ++ "+" ++ show i ++ "];")
    emitPtx ("    shl.b64 " ++ tmp ++ ", " ++ tmp ++ ", " ++ show (i * 8) ++ ";")
    emitPtx ("    or.b64 " ++ acc ++ ", " ++ acc ++ ", " ++ tmp ++ ";")
  pure acc

-- | Emit unaligned byte-safe 32-bit little-endian float read in PTX (shared-aware).
emitPtxReadF32Bytes :: PtxEnv -> String -> PtxM String
emitPtxReadF32Bytes env curReg = do
  (qReg, useGen) <- emitPtxSmemResolve env curReg 4
  let ldOp = if useGen then "ld.u8 " else "ld.global.nc.u8 "
  acc <- freshReg PtxU32
  tmp <- freshReg PtxU32
  fOut <- freshReg PtxF32
  emitPtx ("    " ++ ldOp ++ acc ++ ", [" ++ qReg ++ "+0];")
  forM_ [1..3 :: Int] $ \i -> do
    emitPtx ("    " ++ ldOp ++ tmp ++ ", [" ++ qReg ++ "+" ++ show i ++ "];")
    emitPtx ("    shl.b32 " ++ tmp ++ ", " ++ tmp ++ ", " ++ show (i * 8) ++ ";")
    emitPtx ("    or.b32 " ++ acc ++ ", " ++ acc ++ ", " ++ tmp ++ ";")
  emitPtx ("    mov.b32 " ++ fOut ++ ", " ++ acc ++ ";")
  pure fOut

type PtxTco = Maybe (Var, String, [(Var, (String, PtxRegTy, Ty))])

data PtxRetTarget
  = PtxRetExit
  | PtxRetFunc
  | PtxRetInline [(String, PtxRegTy)] String

emitPtxTcoJump :: PtxEnv -> String -> [(Var, (String, PtxRegTy, Ty))] -> [Triv] -> PtxM ()
emitPtxTcoJump env tcoLbl params rnds = do
  vals <- mapM (loadPtxTriv env) rnds
  tmps <- mapM (\(r, rt, _) -> do
    t <- freshReg rt
    emitPtx ("    mov" ++ ptxRegDeclTy rt ++ " " ++ t ++ ", " ++ r ++ ";")
    pure (t, rt)) vals
  forM_ (zip params tmps) $ \((_, (pReg, pRt, _)), (tReg, _)) ->
    emitPtx ("    mov" ++ ptxRegDeclTy pRt ++ " " ++ pReg ++ ", " ++ tReg ++ ";")
  emitPtx ("    bra " ++ tcoLbl ++ ";")

-- | Check if a helper function can be safely inlined directly into a PTX
-- entry kernel (non-recursive or self-tail-recursive only, no calls to other
-- functions). Eliminates PTX call.uni ABI overhead and lets ptxas unroll loops.
canInlinePtxHelper :: FunDecl -> Bool
canInlinePtxHelper (FunDecl fn _ _ tal _) =
  noOtherCalls fn tal && (not (callsFn fn tal) || ptxHasSelfTailCall fn tal)
  where
    callsFn target = go
      where
        go t = case t of
          TailCall r _           -> r == target
          LetCallT _ _ r _ b     -> r == target || go b
          LetPrimCallT _ _ _ b   -> go b
          LetTrivT _ b           -> go b
          LetIfT _ (_, a, c) b   -> go a || go c || go b
          IfT _ a b              -> go a || go b
          Switch _ _ alts mb     -> anyAlts alts || maybe False go mb
          AssnValsT _ mb         -> maybe False go mb
          LetAvailT _ b          -> go b
          _                      -> False
        anyAlts (TagAlts ls) = any (go . snd) ls
        anyAlts (IntAlts ls) = any (go . snd) ls
    noOtherCalls self = go
      where
        go t = case t of
          TailCall r _           -> r == self
          LetCallT _ _ r _ b     -> r == self && go b
          LetPrimCallT _ _ _ b   -> go b
          LetTrivT _ b           -> go b
          LetIfT _ (_, a, c) b   -> go a && go c && go b
          IfT _ a b              -> go a && go b
          Switch _ _ alts mb     -> allAlts alts && maybe True go mb
          AssnValsT _ mb         -> maybe True go mb
          LetAvailT _ b          -> go b
          _                      -> True
        allAlts (TagAlts ls) = all (go . snd) ls
        allAlts (IntAlts ls) = all (go . snd) ls

emitPtxTail :: FEnv -> M.Map Var FunDecl -> String -> PtxTco -> PtxRetTarget -> PtxEnv -> Tail -> [Ty] -> PtxM ()
emitPtxTail fenv funMap lblPfx tco retTgt env tl retTys = case tl of
  EndOfMain -> pure ()

  RetValsT ts ->
    case retTgt of
      PtxRetExit -> emitPtx "    bra $L_kernel_exit;"
      PtxRetFunc -> do
        vals <- mapM (loadPtxTriv env) ts
        forM_ (zip vals [0 :: Int ..]) $ \((r, rt, _), i) ->
          emitPtx ("    mov" ++ ptxRegDeclTy rt ++ " %ret_" ++ show i ++ ", " ++ r ++ ";")
        emitPtx "    ret;"
      PtxRetInline dstRegs doneLbl -> do
        vals <- mapM (loadPtxTriv env) ts
        forM_ (zip dstRegs vals) $ \((dst, dstRt), (r, _, _)) ->
          emitPtx ("    mov" ++ ptxRegDeclTy dstRt ++ " " ++ dst ++ ", " ++ r ++ ";")
        emitPtx ("    bra " ++ doneLbl ++ ";")

  AssnValsT ls mb -> do
    env' <- foldM (\e (v, t, tr) -> do
      (r, rt, _) <- loadPtxTriv e tr
      case M.lookup v e of
        Just (dst, dstRt, _) -> do
          emitPtx ("    mov" ++ ptxRegDeclTy dstRt ++ " " ++ dst ++ ", " ++ r ++ ";")
          pure e
        Nothing -> pure (M.insert v (r, rt, t) e)) env ls
    case mb of
      Just bod -> emitPtxTail fenv funMap lblPfx tco retTgt env' bod retTys
      Nothing  -> pure ()

  TailCall fn rnds ->
    case tco of
      Just (tcoFn, tcoLbl, tcoParams) | fn == tcoFn ->
        emitPtxTcoJump env tcoLbl tcoParams rnds
      _ -> do
        vals <- mapM (loadPtxTriv env) rnds
        let (_, fnRetTy) = fenv M.! fn
            fnRetList = ptxRetTys fnRetTy
        rRegs <- mapM (\t -> freshReg (tyToPtxReg t)) fnRetList
        let (rSb, _, _) = env M.! toVar "_gib_sbase"
            (rSl, _, _) = env M.! toVar "_gib_slen"
            (rSp, _, _) = env M.! toVar "_gib_sptr"
            retPart = if null rRegs then "" else "(" ++ L.intercalate ", " rRegs ++ "), "
            argPart = "(" ++ L.intercalate ", " (map (\(r,_,_) -> r) vals ++ [rSb, rSl, rSp]) ++ ")"
        emitPtx ("    call.uni " ++ retPart ++ cidStr fn ++ ", " ++ argPart ++ ";")
        case retTgt of
          PtxRetInline dstRegs doneLbl -> do
            forM_ (zip dstRegs rRegs) $ \((dst, dstRt), r) ->
              emitPtx ("    mov" ++ ptxRegDeclTy dstRt ++ " " ++ dst ++ ", " ++ r ++ ";")
            emitPtx ("    bra " ++ doneLbl ++ ";")
          _ -> do
            forM_ (zip3 rRegs fnRetList [0 :: Int ..]) $ \(r, t, i) ->
              emitPtx ("    mov" ++ ptxRegDeclTy (tyToPtxReg t) ++ " %ret_" ++ show i ++ ", " ++ r ++ ";")
            emitPtx "    ret;"

  Goto lbl ->
    emitPtx ("    bra $L_g_" ++ lblPfx ++ cidStr lbl ++ ";")

  ErrT _ ->
    emitPtx "    trap;"

  LetTrivT (vr, rty, rhs) bod -> do
    (r, rt, _) <- loadPtxTriv env rhs
    let env' = M.insert vr (r, rt, rty) env
    emitPtxTail fenv funMap lblPfx tco retTgt env' bod retTys

  IfT tst con els -> do
    (rCond, rtCond, _) <- loadPtxTriv env tst
    p <- freshPred
    lElse <- freshLbl "else"
    lEnd  <- freshLbl "endif"
    let cmpTy = if rtCond == PtxU64 then ".u64" else ".u32"
    emitPtx ("    setp.eq" ++ cmpTy ++ " " ++ p ++ ", " ++ rCond ++ ", 0;")
    emitPtx ("    @" ++ p ++ " bra " ++ lElse ++ ";")
    emitPtxTail fenv funMap lblPfx tco retTgt env con retTys
    emitPtx ("    bra " ++ lEnd ++ ";")
    emitPtx (lElse ++ ":")
    emitPtxTail fenv funMap lblPfx tco retTgt env els retTys
    emitPtx (lEnd ++ ":")

  LetIfT bnds (e0, e1, e2) bod -> do
    -- Allocate destination registers for each bound var
    dstRegs <- mapM (\(v, t) -> do
      let rt = tyToPtxReg t
      r <- freshReg rt
      pure (v, (r, rt, t))) bnds
    let env' = M.fromList dstRegs `M.union` env
        e1'  = rewriteReturns e1 bnds
        e2'  = rewriteReturns e2 bnds
    (rCond, rtCond, _) <- loadPtxTriv env e0
    p <- freshPred
    lElse <- freshLbl "letif_else"
    lEnd  <- freshLbl "letif_end"
    let cmpTy = if rtCond == PtxU64 then ".u64" else ".u32"
    emitPtx ("    setp.eq" ++ cmpTy ++ " " ++ p ++ ", " ++ rCond ++ ", 0;")
    emitPtx ("    @" ++ p ++ " bra " ++ lElse ++ ";")
    emitPtxTail fenv funMap lblPfx Nothing PtxRetFunc env' e1' retTys
    emitPtx ("    bra " ++ lEnd ++ ";")
    emitPtx (lElse ++ ":")
    emitPtxTail fenv funMap lblPfx Nothing PtxRetFunc env' e2' retTys
    emitPtx (lEnd ++ ":")
    emitPtxTail fenv funMap lblPfx tco retTgt env' bod retTys

  Switch lbl tr alts mbDef -> do
    emitPtx ("$L_g_" ++ lblPfx ++ cidStr lbl ++ ":")
    (rScr, rtScr, _) <- loadPtxTriv env tr
    let cmpTy = if rtScr == PtxU64 then ".u64" else ".u32"
        normPtxAlts (TagAlts xs) = [ (ptxTagVal t, tl') | (t, tl') <- xs ]
        normPtxAlts (IntAlts xs) = [ (fromIntegral i :: Integer, tl') | (i, tl') <- xs ]
        ptxTagVal t
          | t == GL.indirectionAlt = 254
          | t == GL.redirectionAlt = 255
          | otherwise              = fromIntegral t
        (cases, defT) = case mbDef of
          Just d  -> (normPtxAlts alts, d)
          Nothing -> let xs = normPtxAlts alts in (L.init xs, snd (last xs))
    lSwEnd <- freshLbl "sw_end"
    caseLbls <- mapM (\(val, tl') -> do
      l <- freshLbl ("case_" ++ show val)
      pure (val, l, tl')) cases
    forM_ caseLbls $ \(val, l, _) -> do
      p <- freshPred
      emitPtx ("    setp.eq" ++ cmpTy ++ " " ++ p ++ ", " ++ rScr ++ ", " ++ show val ++ ";")
      emitPtx ("    @" ++ p ++ " bra " ++ l ++ ";")
    -- default
    emitPtxTail fenv funMap lblPfx tco retTgt env defT retTys
    emitPtx ("    bra " ++ lSwEnd ++ ";")
    -- cases
    forM_ caseLbls $ \(_, l, tl') -> do
      emitPtx (l ++ ":")
      emitPtxTail fenv funMap lblPfx tco retTgt env tl' retTys
      emitPtx ("    bra " ++ lSwEnd ++ ";")
    emitPtx (lSwEnd ++ ":")

  LetCallT False bnds ratr rnds (RetValsT retTrivs)
    | Just (tcoFn, tcoLbl, tcoParams) <- tco
    , ratr == tcoFn
    , length bnds == length retTrivs
    , and [ case t of
              CursorTy -> True
              _        -> VarTriv v == tr
          | ((v, t), tr) <- zip bnds retTrivs ] ->
        emitPtxTcoJump env tcoLbl tcoParams rnds

  LetCallT False bnds ratr rnds bod
    | Just fd@(FunDecl fn fargs fRetTy ftal _) <- M.lookup ratr funMap
    , canInlinePtxHelper fd -> do
        vals <- mapM (loadPtxTriv env) rnds
        rRegs <- mapM (\(v, t) -> do
          let rt = tyToPtxReg t
          r <- freshReg rt
          pure (v, (r, rt, t))) bnds
        pRegs <- mapM (\((pv, pt), (vr, vrt, _)) -> do
          r <- freshReg vrt
          emitPtx ("    mov" ++ ptxRegDeclTy vrt ++ " " ++ r ++ ", " ++ vr ++ ";")
          pure (pv, (r, vrt, pt))) (zip fargs vals)
        lLoop <- freshLbl "inl_tco"
        lDone <- freshLbl "inl_done"
        let inlPfx = drop 1 lDone ++ "_"
            (rSb, _, _) = env M.! toVar "_gib_sbase"
            (rSl, _, _) = env M.! toVar "_gib_slen"
            (rSp, _, _) = env M.! toVar "_gib_sptr"
            inlEnv = M.insert (toVar "_gib_sbase") (rSb, PtxU64, IntTy)
                   $ M.insert (toVar "_gib_slen")  (rSl, PtxU64, IntTy)
                   $ M.insert (toVar "_gib_sptr")  (rSp, PtxU64, IntTy)
                   $ M.fromList pRegs
            useTco = ptxHasSelfTailCall fn ftal
            inlTco = if useTco then Just (fn, lLoop, pRegs) else Nothing
            dstRegs = [ (r, rt) | (_, (r, rt, _)) <- rRegs ]
        when useTco (emitPtx (lLoop ++ ":"))
        emitPtxTail fenv (M.delete ratr funMap) inlPfx inlTco (PtxRetInline dstRegs lDone) inlEnv ftal (ptxRetTys fRetTy)
        emitPtx (lDone ++ ":")
        let env' = M.fromList rRegs `M.union` env
        emitPtxTail fenv funMap lblPfx tco retTgt env' bod retTys

  LetCallT _ bnds ratr rnds bod -> do
    vals <- mapM (loadPtxTriv env) rnds
    rRegs <- mapM (\(v, t) -> do
      let rt = tyToPtxReg t
      r <- freshReg rt
      pure (v, (r, rt, t))) bnds
    let retPart = if null rRegs then "" else "(" ++ L.intercalate ", " [r | (_, (r,_,_)) <- rRegs] ++ "), "
        (rSb, _, _) = env M.! toVar "_gib_sbase"
        (rSl, _, _) = env M.! toVar "_gib_slen"
        (rSp, _, _) = env M.! toVar "_gib_sptr"
        argPart = "(" ++ L.intercalate ", " (map (\(r,_,_) -> r) vals ++ [rSb, rSl, rSp]) ++ ")"
    emitPtx ("    call.uni " ++ retPart ++ cidStr ratr ++ ", " ++ argPart ++ ";")
    let env' = M.fromList rRegs `M.union` env
    emitPtxTail fenv funMap lblPfx tco retTgt env' bod retTys

  LetPrimCallT bnds prm rnds bod -> do
    env' <- emitPtxPrim env bnds prm rnds
    emitPtxTail fenv funMap lblPfx tco retTgt env' bod retTys

  LetAvailT _ bod ->
    emitPtxTail fenv funMap lblPfx tco retTgt env bod retTys

  other -> error ("CodegenPTX: unsupported Tail in PTX emitter: " ++ show other)

emitPtxPrim :: PtxEnv -> [(Var, Ty)] -> Prim -> [Triv] -> PtxM PtxEnv
emitPtxPrim env bnds prm rnds = case prm of
  AddP -> emitPtxArith "add.s64" "add.f32"
  SubP -> emitPtxArith "sub.s64" "sub.f32"
  MulP -> emitPtxArith "mul.lo.s64" "mul.f32"
  DivP -> emitPtxArith "div.s64" "div.rn.f32"
  ModP -> emitPtxArith "rem.s64" "rem.s64"

  EqP   -> emitPtxCmp "eq"
  LtP   -> emitPtxCmp "lt"
  GtP   -> emitPtxCmp "gt"
  LtEqP -> emitPtxCmp "le"
  GtEqP -> emitPtxCmp "ge"
  EqSymP -> emitPtxCmp "eq"

  OrP -> do
    let [(outV, outT)] = bnds; [l, r] = rnds
    (rl, _, _) <- loadPtxTriv env l
    (rr, _, _) <- loadPtxTriv env r
    ro <- freshReg PtxU32
    emitPtx ("    or.b32 " ++ ro ++ ", " ++ rl ++ ", " ++ rr ++ ";")
    pure (M.insert outV (ro, PtxU32, outT) env)

  AndP -> do
    let [(outV, outT)] = bnds; [l, r] = rnds
    (rl, _, _) <- loadPtxTriv env l
    (rr, _, _) <- loadPtxTriv env r
    ro <- freshReg PtxU32
    emitPtx ("    and.b32 " ++ ro ++ ", " ++ rl ++ ", " ++ rr ++ ";")
    pure (M.insert outV (ro, PtxU32, outT) env)

  FSqrtP -> do
    let [(outV, outT)] = bnds; [a] = rnds
    (ra, _, _) <- loadPtxTriv env a
    ro <- freshReg PtxF32
    emitPtx ("    sqrt.approx.f32 " ++ ro ++ ", " ++ ra ++ ";")
    pure (M.insert outV (ro, PtxF32, outT) env)

  FloatToIntP -> do
    let [(outV, outT)] = bnds; [a] = rnds
    (ra, _, _) <- loadPtxTriv env a
    ro <- freshReg PtxU64
    emitPtx ("    cvt.rzi.s64.f32 " ++ ro ++ ", " ++ ra ++ ";")
    pure (M.insert outV (ro, PtxU64, outT) env)

  IntToFloatP -> do
    let [(outV, outT)] = bnds; [a] = rnds
    (ra, _, _) <- loadPtxTriv env a
    ro <- freshReg PtxF32
    emitPtx ("    cvt.rn.f32.s64 " ++ ro ++ ", " ++ ra ++ ";")
    pure (M.insert outV (ro, PtxF32, outT) env)

  ReadTag -> do
    let [(tagV, tagT), (curV, curT)] = bnds; [cur] = rnds
    (rCur, _, _) <- loadPtxTriv env cur
    (qReg, useGen) <- emitPtxSmemResolve env rCur 1
    let ldOp = if useGen then "ld.u8 " else "ld.global.nc.u8 "
    rTag <- freshReg PtxU32
    rNxt <- freshReg PtxU64
    emitPtx ("    " ++ ldOp ++ rTag ++ ", [" ++ qReg ++ "];")
    emitPtx ("    add.u64 " ++ rNxt ++ ", " ++ rCur ++ ", 1;")
    pure (M.insert curV (rNxt, PtxU64, curT) (M.insert tagV (rTag, PtxU32, tagT) env))

  ReadScalar s -> do
    let [(valV, valT), (curV, curT)] = bnds; [cur] = rnds
    (rCur, _, _) <- loadPtxTriv env cur
    rNxt <- freshReg PtxU64
    case s of
      IntS -> do
        rv <- emitPtxReadU64Bytes env rCur
        emitPtx ("    add.u64 " ++ rNxt ++ ", " ++ rCur ++ ", 8;")
        pure (M.insert curV (rNxt, PtxU64, curT) (M.insert valV (rv, PtxU64, valT) env))
      SymS -> do
        rv <- emitPtxReadU64Bytes env rCur
        emitPtx ("    add.u64 " ++ rNxt ++ ", " ++ rCur ++ ", 8;")
        pure (M.insert curV (rNxt, PtxU64, curT) (M.insert valV (rv, PtxU64, valT) env))
      FloatS -> do
        rv <- emitPtxReadF32Bytes env rCur
        emitPtx ("    add.u64 " ++ rNxt ++ ", " ++ rCur ++ ", 4;")
        pure (M.insert curV (rNxt, PtxU64, curT) (M.insert valV (rv, PtxF32, valT) env))
      BoolS -> do
        (qReg, useGen) <- emitPtxSmemResolve env rCur 1
        let ldOp = if useGen then "ld.u8 " else "ld.global.nc.u8 "
        rv <- freshReg PtxU32
        emitPtx ("    " ++ ldOp ++ rv ++ ", [" ++ qReg ++ "];")
        emitPtx ("    add.u64 " ++ rNxt ++ ", " ++ rCur ++ ", 1;")
        pure (M.insert curV (rNxt, PtxU64, curT) (M.insert valV (rv, PtxU32, valT) env))
      CharS -> do
        (qReg, useGen) <- emitPtxSmemResolve env rCur 1
        let ldOp = if useGen then "ld.u8 " else "ld.global.nc.u8 "
        rv <- freshReg PtxU32
        emitPtx ("    " ++ ldOp ++ rv ++ ", [" ++ qReg ++ "];")
        emitPtx ("    add.u64 " ++ rNxt ++ ", " ++ rCur ++ ", 1;")
        pure (M.insert curV (rNxt, PtxU64, curT) (M.insert valV (rv, PtxU32, valT) env))

  ReadCursor -> do
    let [(nxtV, nxtT), (aftV, aftT)] = bnds; [cur] = rnds
    (rCur, _, _) <- loadPtxTriv env cur
    rVal <- emitPtxReadU64Bytes env rCur
    rAft <- freshReg PtxU64
    emitPtx ("    add.u64 " ++ rAft ++ ", " ++ rCur ++ ", 8;")
    pure (M.insert aftV (rAft, PtxU64, aftT) (M.insert nxtV (rVal, PtxU64, nxtT) env))

  ReadTaggedCursor -> do
    let [(nxtV, nxtT), (aftV, aftT), (tagV, tagT)] = bnds; [cur] = rnds
    (rCur, _, _) <- loadPtxTriv env cur
    rRaw <- emitPtxReadU64Bytes env rCur
    rPtr <- freshReg PtxU64
    rAft <- freshReg PtxU64
    rTag <- freshReg PtxU64
    emitPtx ("    and.b64 " ++ rPtr ++ ", " ++ rRaw ++ ", 0x0000FFFFFFFFFFFF;")
    emitPtx ("    add.u64 " ++ rAft ++ ", " ++ rCur ++ ", 8;")
    emitPtx ("    shr.u64 " ++ rTag ++ ", " ++ rRaw ++ ", 48;")
    pure (M.insert tagV (rTag, PtxU64, tagT)
          (M.insert aftV (rAft, PtxU64, aftT)
          (M.insert nxtV (rPtr, PtxU64, nxtT) env)))

  VNthP elty -> do
    let [(outV, outT)] = bnds; [vec, idx] = rnds
    (rIdx, _, _) <- loadPtxTriv env idx
    rEa <- case vec of
      VarTriv vv
        | Just (rBase, _, _) <- M.lookup (varAppend vv "_vbase") env
        , Just (rEs, _, _)   <- M.lookup (varAppend vv "_ves")   env -> do
            r <- freshReg PtxU64
            emitPtx ("    mad.lo.u64 " ++ r ++ ", " ++ rIdx ++ ", " ++ rEs ++ ", " ++ rBase ++ ";")
            pure r
      _ -> do
            (rVec, _, _) <- loadPtxTriv env vec
            rLo <- freshReg PtxU64
            rEs <- freshReg PtxU64
            rDp <- freshReg PtxU64
            rIi <- freshReg PtxU64
            r   <- freshReg PtxU64
            emitPtx ("    ld.global.nc.s64 " ++ rLo ++ ", [" ++ rVec ++ "+0];")
            emitPtx ("    ld.global.nc.u64 " ++ rEs ++ ", [" ++ rVec ++ "+16];")
            emitPtx ("    ld.global.nc.u64 " ++ rDp ++ ", [" ++ rVec ++ "+24];")
            emitPtx ("    add.s64 " ++ rIi ++ ", " ++ rLo ++ ", " ++ rIdx ++ ";")
            emitPtx ("    mad.lo.u64 " ++ r ++ ", " ++ rIi ++ ", " ++ rEs ++ ", " ++ rDp ++ ";")
            pure r
    let rt = tyToPtxReg elty
    rOut <- freshReg rt
    let ldOp = case rt of
                 PtxF32 -> "ld.global.nc.f32"
                 PtxU32 -> "ld.global.nc.u8"
                 PtxU64 -> "ld.global.nc.u64"
    emitPtx ("    " ++ ldOp ++ " " ++ rOut ++ ", [" ++ rEa ++ "];")
    pure (M.insert outV (rOut, rt, outT) env)

  VLengthP _ -> do
    let [(outV, outT)] = bnds; [vec] = rnds
    (rVec, _, _) <- loadPtxTriv env vec
    rLo <- freshReg PtxU64
    rHi <- freshReg PtxU64
    rOut <- freshReg PtxU64
    emitPtx ("    ld.global.nc.s64 " ++ rLo ++ ", [" ++ rVec ++ "+0];")
    emitPtx ("    ld.global.nc.s64 " ++ rHi ++ ", [" ++ rVec ++ "+8];")
    emitPtx ("    sub.s64 " ++ rOut ++ ", " ++ rHi ++ ", " ++ rLo ++ ";")
    pure (M.insert outV (rOut, PtxU64, outT) env)

  InplaceVUpdateP elty -> do
    let [(outV, outT)] = bnds; [vec, idx, val] = rnds
    (rVec, _, _) <- loadPtxTriv env vec
    (rIdx, _, _) <- loadPtxTriv env idx
    (rVal, rtVal, _) <- loadPtxTriv env val
    rEa <- case vec of
      VarTriv vv
        | Just (rBase, _, _) <- M.lookup (varAppend vv "_vbase") env
        , Just (rEs, _, _)   <- M.lookup (varAppend vv "_ves")   env -> do
            r <- freshReg PtxU64
            emitPtx ("    mad.lo.u64 " ++ r ++ ", " ++ rIdx ++ ", " ++ rEs ++ ", " ++ rBase ++ ";")
            pure r
      _ -> do
            rLo <- freshReg PtxU64
            rEs <- freshReg PtxU64
            rDp <- freshReg PtxU64
            rIi <- freshReg PtxU64
            r   <- freshReg PtxU64
            emitPtx ("    ld.global.nc.s64 " ++ rLo ++ ", [" ++ rVec ++ "+0];")
            emitPtx ("    ld.global.nc.u64 " ++ rEs ++ ", [" ++ rVec ++ "+16];")
            emitPtx ("    ld.global.nc.u64 " ++ rDp ++ ", [" ++ rVec ++ "+24];")
            emitPtx ("    add.s64 " ++ rIi ++ ", " ++ rLo ++ ", " ++ rIdx ++ ";")
            emitPtx ("    mad.lo.u64 " ++ r ++ ", " ++ rIi ++ ", " ++ rEs ++ ", " ++ rDp ++ ";")
            pure r
    let stOp = case tyToPtxReg elty of
                 PtxF32 -> "st.global.f32"
                 PtxU32 -> "st.global.u8"
                 PtxU64 -> "st.global.u64"
    _ <- pure rtVal
    emitPtx ("    " ++ stOp ++ " [" ++ rEa ++ "], " ++ rVal ++ ";")
    pure (M.insert outV (rVec, PtxU64, outT) env)

  other -> error ("CodegenPTX: unsupported Prim in PTX emitter: " ++ show other)
  where
    emitPtxArith intOp fltOp = do
      let [(outV, outT)] = bnds; [l, r] = rnds
      (rl, rtl, _) <- loadPtxTriv env l
      (rr, _, _)   <- loadPtxTriv env r
      let (op, rt) = if rtl == PtxF32 || outT == FloatTy
                     then (fltOp, PtxF32)
                     else (intOp, PtxU64)
      ro <- freshReg rt
      emitPtx ("    " ++ op ++ " " ++ ro ++ ", " ++ rl ++ ", " ++ rr ++ ";")
      pure (M.insert outV (ro, rt, outT) env)

    emitPtxCmp cmpOp = do
      let [(outV, outT)] = bnds; [l, r] = rnds
      (rl, rtl, _) <- loadPtxTriv env l
      (rr, _, _)   <- loadPtxTriv env r
      p <- freshPred
      ro <- freshReg PtxU32
      let ptxTy = case rtl of
                    PtxF32 -> ".f32"
                    PtxU32 -> ".u32"
                    PtxU64 -> ".s64"
      emitPtx ("    setp." ++ cmpOp ++ ptxTy ++ " " ++ p ++ ", " ++ rl ++ ", " ++ rr ++ ";")
      emitPtx ("    selp.u32 " ++ ro ++ ", 1, 0, " ++ p ++ ";")
      pure (M.insert outV (ro, PtxU32, outT) env)

--------------------------------------------------------------------------------
-- * Associative Vector Reduction & Raw PTX 7.8 Warp-Shuffle Emitter (Approach 6)
--------------------------------------------------------------------------------

data VectorReduceSpec = VectorReduceSpec
  { vrsIdxParam :: Var
  , vrsEndParam :: Var
  , vrsAccParam :: Var
  , vrsAccTy    :: Ty
  , vrsBaseRet  :: [Triv]
  , vrsStepTail :: Tail
  }

detectVectorReduce :: S.Set Var -> M.Map Var VectorLoopSpec -> FunDecl -> Maybe VectorReduceSpec
detectVectorReduce devFns vecLoops (FunDecl fnName args retTy body _)
  | M.member fnName vecLoops = Nothing
  | otherwise = do
      accTy <- extractScalarRetTy retTy
      case body of
        LetPrimCallT [(cmpV, BoolTy)] cmpPrim [VarTriv a, VarTriv b]
                     (IfT (VarTriv cmpV') brTrue brFalse)
          | cmpV == cmpV' -> do
              (idxV, endV, baseBr, stepBr) <- matchRedCond cmpPrim a b brTrue brFalse
              guardIntParam idxV
              guardIntParam endV
              baseRetTrivs <- matchBaseRet baseBr
              accV <- findAccParam accTy idxV endV baseRetTrivs
              stepBody <- extractReduceStep fnName args idxV endV accV accTy stepBr
              if isDeviceSafeTail devFns stepBody && noVarRef accV stepBody
                 then Just (VectorReduceSpec idxV endV accV accTy baseRetTrivs stepBody)
                 else Nothing
        _ -> Nothing
  where
    argMap = M.fromList args
    extractScalarRetTy IntTy   = Just IntTy
    extractScalarRetTy FloatTy = Just FloatTy
    extractScalarRetTy (ProdTy ts) =
      case [ t | t <- ts, t == IntTy || t == FloatTy ] of
        [t] -> Just t
        _   -> Nothing
    extractScalarRetTy _ = Nothing
    guardIntParam v = case M.lookup v argMap of Just IntTy -> Just (); _ -> Nothing
    matchRedCond EqP   a b bt bf = Just (a, b, bt, bf)
    matchRedCond GtEqP a b bt bf = Just (a, b, bt, bf)
    matchRedCond LtP   a b bt bf = Just (a, b, bf, bt)
    matchRedCond _     _ _ _  _  = Nothing
    matchBaseRet (RetValsT ts) | all isParamTriv ts = Just ts
    matchBaseRet _                                  = Nothing
    isParamTriv (VarTriv v) = M.member v argMap
    isParamTriv _           = False
    findAccParam accTy idxV endV ts =
      case [ v | VarTriv v <- ts, v /= idxV && v /= endV, M.lookup v argMap == Just accTy ] of
        [v] -> Just v
        _   -> Nothing

extractReduceStep :: Var -> [(Var, Ty)] -> Var -> Var -> Var -> Ty -> Tail -> Maybe Tail
extractReduceStep fnName args idxV _endV accV accTy tl0 = go M.empty tl0
  where
    paramNames = map fst args
    go :: M.Map Var (Prim, [Triv]) -> Tail -> Maybe Tail
    go prims tl = case tl of
      LetPrimCallT [(v, t)] AddP rnds@[a, b] bod
        | a == VarTriv accV || b == VarTriv accV -> do
            let contrib = if a == VarTriv accV then b else a
            go (M.insert v (AddP, [VarTriv accV, contrib]) prims) bod
        | otherwise -> do
            bod' <- go (M.insert v (AddP, rnds) prims) bod
            Just (LetPrimCallT [(v, t)] AddP rnds bod')
      LetPrimCallT bnds p rnds bod -> do
        let prims' = case bnds of [(v, _)] -> M.insert v (p, rnds) prims; _ -> prims
        bod' <- go prims' bod
        Just (LetPrimCallT bnds p rnds bod')
      LetCallT False bnds r rnds (RetValsT retTrivs)
        | r == fnName && map (VarTriv . fst) bnds == retTrivs ->
            checkRedRecCall prims rnds
      LetCallT False bnds r rnds bod -> do
        bod' <- go prims bod
        Just (LetCallT False bnds r rnds bod')
      LetTrivT bnd bod -> do
        bod' <- go prims bod
        Just (LetTrivT bnd bod')
      TailCall r rnds
        | r == fnName -> checkRedRecCall prims rnds
      _ -> Nothing
    checkRedRecCall prims rnds
      | length rnds /= length paramNames = Nothing
      | otherwise = do
          mContrib <- foldM checkOne Nothing (zip paramNames rnds)
          contrib  <- mContrib
          Just (AssnValsT [(toVar "_gib_contrib", accTy, contrib)] Nothing)
      where
        checkOne acc (p, tr)
          | p == idxV = if isIdxPlusOne prims idxV tr then Just acc else Nothing
          | p == accV = case tr of
              VarTriv v -> case M.lookup v prims of
                Just (AddP, [VarTriv av, contrib]) | av == accV -> Just (Just contrib)
                _ -> Nothing
              _ -> Nothing
          | otherwise = if tr == VarTriv p then Just acc else Nothing
    isIdxPlusOne prims iv (VarTriv v) = case M.lookup v prims of
      Just (AddP, [VarTriv a, IntTriv 1]) -> a == iv
      Just (AddP, [IntTriv 1, VarTriv a]) -> a == iv
      _ -> False
    isIdxPlusOne _ _ _ = False

noVarRef :: Var -> Tail -> Bool
noVarRef target = go
  where
    trivOk (VarTriv v) = v /= target
    trivOk _           = True
    go tl = case tl of
      RetValsT ts             -> all trivOk ts
      AssnValsT ls mb         -> all (\(_, _, t) -> trivOk t) ls && maybe True go mb
      LetCallT _ _ _ rnds b   -> all trivOk rnds && go b
      LetPrimCallT _ _ rnds b -> all trivOk rnds && go b
      LetTrivT (_, _, t) b    -> trivOk t && go b
      LetIfT _ (t, a, c) b    -> trivOk t && go a && go c && go b
      IfT t a b               -> trivOk t && go a && go b
      Switch _ t alts mb      -> trivOk t && allAlts alts && maybe True go mb
      TailCall _ rnds         -> all trivOk rnds
      LetAvailT _ b           -> go b
      _                       -> True
    allAlts (TagAlts ls) = all (go . snd) ls
    allAlts (IntAlts ls) = all (go . snd) ls

-- | Emit raw PTX 7.8 64-bit warp-shuffle down sum on a .u64 register.
emitPtxWarpReduceI64 :: String -> PtxM ()
emitPtxWarpReduceI64 rdAcc = do
  rLo   <- freshReg PtxU32
  rHi   <- freshReg PtxU32
  rLoS  <- freshReg PtxU32
  rHiS  <- freshReg PtxU32
  rdShf <- freshReg PtxU64
  forM_ [16, 8, 4, 2, 1 :: Int] $ \off -> do
    emitPtx ("    mov.b64 {" ++ rLo ++ ", " ++ rHi ++ "}, " ++ rdAcc ++ ";")
    emitPtx ("    shfl.sync.down.b32 " ++ rLoS ++ ", " ++ rLo ++ ", " ++ show off ++ ", 31, 0xffffffff;")
    emitPtx ("    shfl.sync.down.b32 " ++ rHiS ++ ", " ++ rHi ++ ", " ++ show off ++ ", 31, 0xffffffff;")
    emitPtx ("    mov.b64 " ++ rdShf ++ ", {" ++ rLoS ++ ", " ++ rHiS ++ "};")
    emitPtx ("    add.s64 " ++ rdAcc ++ ", " ++ rdAcc ++ ", " ++ rdShf ++ ";")

-- | Emit raw PTX 7.8 32-bit float warp-shuffle down sum on a .f32 register.
emitPtxWarpReduceF32 :: String -> PtxM ()
emitPtxWarpReduceF32 fAcc = do
  fShf <- freshReg PtxF32
  forM_ [16, 8, 4, 2, 1 :: Int] $ \off -> do
    emitPtx ("    shfl.sync.down.b32 " ++ fShf ++ ", " ++ fAcc ++ ", " ++ show off ++ ", 31, 0xffffffff;")
    emitPtx ("    add.f32 " ++ fAcc ++ ", " ++ fAcc ++ ", " ++ fShf ++ ";")

-- | Emit a complete PTX 7.8 module with helper .func definitions and a
-- grid-stride warp-shuffle + shared-memory .visible .entry reduction kernel.
emitPtxReduceModule :: FEnv -> M.Map Var FunDecl -> S.Set Var -> Var -> [(Var, Ty)] -> VectorReduceSpec -> String
emitPtxReduceModule fenv funMap _devFns nam args vrs =
  let helpers    = filter (\fd -> funName fd /= nam) (collectCalledFns funMap (vrsStepTail vrs))
      helperStrs = map (emitPtxHelperFn fenv funMap) helpers
      entryStr   = emitPtxReduceEntry fenv funMap nam args vrs
  in unlines $
       [ ".version 7.8"
       , ".target sm_80"
       , ".address_size 64"
       , ""
       ] ++ helperStrs ++ [entryStr]

emitPtxReduceEntry :: FEnv -> M.Map Var FunDecl -> Var -> [(Var, Ty)] -> VectorReduceSpec -> String
emitPtxReduceEntry fenv funMap nam args vrs =
  let kName   = cidStr nam ++ "_ptx_reduce_kernel"
      mTree   = pickTreeCursor args
      hasTree = case mTree of Just _ -> True; Nothing -> False
      accV    = vrsAccParam vrs
      accT    = vrsAccTy vrs
      accRt   = tyToPtxReg accT
      kArgs   = [ (v, t) | (v, t) <- args, v /= accV ]
      paramDecls = L.intercalate ", " $
        [ ".param " ++ ptxRegDeclTy (tyToPtxReg t) ++ " _p_" ++ show i
        | ((_, t), i) <- zip kArgs [0 :: Int ..] ]
        ++ [".param .u64 _p_smem_len" | hasTree]
        ++ [".param .u64 _p_out"]
      ((), st) = runState (do
        pRegs <- mapM (\((v, t), i) -> do
          let rt = tyToPtxReg t
          r <- freshReg rt
          emitPtx ("    ld.param" ++ ptxRegDeclTy rt ++ " " ++ r ++ ", [_p_" ++ show i ++ "];")
          pure (v, (r, rt, t))) (zip kArgs [0 :: Int ..])
        rdOut <- freshReg PtxU64
        emitPtx ("    ld.param.u64 " ++ rdOut ++ ", [_p_out];")
        env0 <- hoistPtxVecDescs kArgs (M.fromList pRegs)
        let (startReg, _, _) = env0 M.! vrsIdxParam vrs
            (endReg, _, _)   = env0 M.! vrsEndParam vrs
        envS <- case mTree of
          Just tc -> do
            let (tReg, _, _) = env0 M.! tc
            rSlen <- freshReg PtxU64
            emitPtx ("    ld.param.u64 " ++ rSlen ++ ", [_p_smem_len];")
            rSptr <- emitPtxSmemPreload tReg rSlen
            pure (M.insert (toVar "_gib_sbase") (tReg, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_slen") (rSlen, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_sptr") (rSptr, PtxU64, IntTy) env0)
          Nothing -> do
            rZ <- freshReg PtxU64
            emitPtx ("    mov.u64 " ++ rZ ++ ", 0;")
            pure (M.insert (toVar "_gib_sbase") (rZ, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_slen") (rZ, PtxU64, IntTy)
                 $ M.insert (toVar "_gib_sptr") (rZ, PtxU64, IntTy) env0)
        -- Grid-stride loop setup
        rCta <- freshReg PtxU32
        rNtd <- freshReg PtxU32
        rNct <- freshReg PtxU32
        rTid <- freshReg PtxU32
        rLin <- freshReg PtxU32
        rStr <- freshReg PtxU32
        rdLin <- freshReg PtxU64
        rdStr <- freshReg PtxU64
        rdIdx <- freshReg PtxU64
        rAcc  <- freshReg accRt
        rCon  <- freshReg accRt
        pDone <- freshPred
        emitPtx ("    mov.u32 " ++ rCta ++ ", %ctaid.x;")
        emitPtx ("    mov.u32 " ++ rNtd ++ ", %ntid.x;")
        emitPtx ("    mov.u32 " ++ rNct ++ ", %nctaid.x;")
        emitPtx ("    mov.u32 " ++ rTid ++ ", %tid.x;")
        emitPtx ("    mad.lo.u32 " ++ rLin ++ ", " ++ rCta ++ ", " ++ rNtd ++ ", " ++ rTid ++ ";")
        emitPtx ("    mul.lo.u32 " ++ rStr ++ ", " ++ rNct ++ ", " ++ rNtd ++ ";")
        emitPtx ("    cvt.u64.u32 " ++ rdLin ++ ", " ++ rLin ++ ";")
        emitPtx ("    cvt.u64.u32 " ++ rdStr ++ ", " ++ rStr ++ ";")
        emitPtx ("    add.s64 " ++ rdIdx ++ ", " ++ startReg ++ ", " ++ rdLin ++ ";")
        if accT == FloatTy
          then emitPtx ("    mov.f32 " ++ rAcc ++ ", 0f00000000;")
          else emitPtx ("    mov.s64 " ++ rAcc ++ ", 0;")
        -- 4x unrolled grid-stride loop (overlaps independent loads/SFU ops)
        rdStr2 <- freshReg PtxU64
        rdStr3 <- freshReg PtxU64
        rdStr4 <- freshReg PtxU64
        rdIdx1 <- freshReg PtxU64
        rdIdx2 <- freshReg PtxU64
        rdIdx3 <- freshReg PtxU64
        pTail  <- freshPred
        emitPtx ("    shl.b64 " ++ rdStr2 ++ ", " ++ rdStr ++ ", 1;")
        emitPtx ("    add.s64 " ++ rdStr3 ++ ", " ++ rdStr2 ++ ", " ++ rdStr ++ ";")
        emitPtx ("    shl.b64 " ++ rdStr4 ++ ", " ++ rdStr ++ ", 2;")
        emitPtx "$L_gstride_unroll4:"
        emitPtx ("    add.s64 " ++ rdIdx3 ++ ", " ++ rdIdx ++ ", " ++ rdStr3 ++ ";")
        emitPtx ("    setp.ge.s64 " ++ pTail ++ ", " ++ rdIdx3 ++ ", " ++ endReg ++ ";")
        emitPtx ("    @" ++ pTail ++ " bra $L_gstride_loop;")
        emitPtx ("    add.s64 " ++ rdIdx1 ++ ", " ++ rdIdx ++ ", " ++ rdStr ++ ";")
        emitPtx ("    add.s64 " ++ rdIdx2 ++ ", " ++ rdIdx ++ ", " ++ rdStr2 ++ ";")
        forM_ [rdIdx, rdIdx1, rdIdx2, rdIdx3] $ \idxR -> do
          rConU <- freshReg accRt
          let envU = M.insert (toVar "_gib_contrib") (rConU, accRt, accT)
                   $ M.insert (vrsIdxParam vrs) (idxR, PtxU64, IntTy) envS
          emitPtxTail fenv funMap "" Nothing PtxRetFunc envU (vrsStepTail vrs) []
          if accT == FloatTy
            then emitPtx ("    add.f32 " ++ rAcc ++ ", " ++ rAcc ++ ", " ++ rConU ++ ";")
            else emitPtx ("    add.s64 " ++ rAcc ++ ", " ++ rAcc ++ ", " ++ rConU ++ ";")
        emitPtx ("    add.s64 " ++ rdIdx ++ ", " ++ rdIdx ++ ", " ++ rdStr4 ++ ";")
        emitPtx "    bra $L_gstride_unroll4;"
        emitPtx "$L_gstride_loop:"
        emitPtx ("    setp.ge.s64 " ++ pDone ++ ", " ++ rdIdx ++ ", " ++ endReg ++ ";")
        emitPtx ("    @" ++ pDone ++ " bra $L_gstride_done;")
        let env1 = M.insert (toVar "_gib_contrib") (rCon, accRt, accT)
                 $ M.insert (vrsIdxParam vrs) (rdIdx, PtxU64, IntTy) envS
        emitPtxTail fenv funMap "" Nothing PtxRetFunc env1 (vrsStepTail vrs) []
        if accT == FloatTy
          then emitPtx ("    add.f32 " ++ rAcc ++ ", " ++ rAcc ++ ", " ++ rCon ++ ";")
          else emitPtx ("    add.s64 " ++ rAcc ++ ", " ++ rAcc ++ ", " ++ rCon ++ ";")
        emitPtx ("    add.s64 " ++ rdIdx ++ ", " ++ rdIdx ++ ", " ++ rdStr ++ ";")
        emitPtx "    bra $L_gstride_loop;"
        emitPtx "$L_gstride_done:"
        -- Stage 1: Warp-level shuffle reduction
        if accT == FloatTy
          then emitPtxWarpReduceF32 rAcc
          else emitPtxWarpReduceI64 rAcc
        -- Stage 2: Shared-memory block reduction across up to 8 warps (256 threads)
        rLane   <- freshReg PtxU32
        rWarp   <- freshReg PtxU32
        rNwarps <- freshReg PtxU32
        rOff    <- freshReg PtxU32
        rdSbase <- freshReg PtxU64
        rdSoff  <- freshReg PtxU64
        rdSptr  <- freshReg PtxU64
        pLane0  <- freshPred
        pWarp0  <- freshPred
        pInW    <- freshPred
        emitPtx ("    and.b32 " ++ rLane ++ ", " ++ rTid ++ ", 31;")
        emitPtx ("    shr.u32 " ++ rWarp ++ ", " ++ rTid ++ ", 5;")
        emitPtx ("    setp.ne.u32 " ++ pLane0 ++ ", " ++ rLane ++ ", 0;")
        emitPtx ("    @" ++ pLane0 ++ " bra $L_skip_sstore;")
        emitPtx ("    cvta.shared.u64 " ++ rdSbase ++ ", _s_warp;")
        let elemShift = if accT == FloatTy then "2" else "3"
        emitPtx ("    shl.b32 " ++ rOff ++ ", " ++ rWarp ++ ", " ++ elemShift ++ ";")
        emitPtx ("    cvt.u64.u32 " ++ rdSoff ++ ", " ++ rOff ++ ";")
        emitPtx ("    add.u64 " ++ rdSptr ++ ", " ++ rdSbase ++ ", " ++ rdSoff ++ ";")
        if accT == FloatTy
          then emitPtx ("    st.f32 [" ++ rdSptr ++ "], " ++ rAcc ++ ";")
          else emitPtx ("    st.u64 [" ++ rdSptr ++ "], " ++ rAcc ++ ";")
        emitPtx "$L_skip_sstore:"
        emitPtx "    bar.sync 0;"
        emitPtx ("    setp.ne.u32 " ++ pWarp0 ++ ", " ++ rWarp ++ ", 0;")
        emitPtx ("    @" ++ pWarp0 ++ " bra $L_reduce_exit;")
        emitPtx ("    add.u32 " ++ rNwarps ++ ", " ++ rNtd ++ ", 31;")
        emitPtx ("    shr.u32 " ++ rNwarps ++ ", " ++ rNwarps ++ ", 5;")
        emitPtx ("    setp.lt.u32 " ++ pInW ++ ", " ++ rLane ++ ", " ++ rNwarps ++ ";")
        if accT == FloatTy
          then emitPtx ("    mov.f32 " ++ rAcc ++ ", 0f00000000;")
          else emitPtx ("    mov.s64 " ++ rAcc ++ ", 0;")
        emitPtx ("    @!" ++ pInW ++ " bra $L_skip_sload;")
        emitPtx ("    cvta.shared.u64 " ++ rdSbase ++ ", _s_warp;")
        emitPtx ("    shl.b32 " ++ rOff ++ ", " ++ rLane ++ ", " ++ elemShift ++ ";")
        emitPtx ("    cvt.u64.u32 " ++ rdSoff ++ ", " ++ rOff ++ ";")
        emitPtx ("    add.u64 " ++ rdSptr ++ ", " ++ rdSbase ++ ", " ++ rdSoff ++ ";")
        if accT == FloatTy
          then emitPtx ("    ld.f32 " ++ rAcc ++ ", [" ++ rdSptr ++ "];")
          else emitPtx ("    ld.u64 " ++ rAcc ++ ", [" ++ rdSptr ++ "];")
        emitPtx "$L_skip_sload:"
        if accT == FloatTy
          then emitPtxWarpReduceF32 rAcc
          else emitPtxWarpReduceI64 rAcc
        emitPtx ("    @" ++ pLane0 ++ " bra $L_reduce_exit;")
        if accT == FloatTy
          then do
            fJunk <- freshReg PtxF32
            emitPtx ("    atom.global.add.f32 " ++ fJunk ++ ", [" ++ rdOut ++ "], " ++ rAcc ++ ";")
          else do
            rdJunk <- freshReg PtxU64
            emitPtx ("    atom.global.add.u64 " ++ rdJunk ++ ", [" ++ rdOut ++ "], " ++ rAcc ++ ";")
        emitPtx "$L_reduce_exit:"
        emitPtx "    ret;"
        ) initPtxSt
      treeSmemDecl = ["    .shared .align 16 .b8 _s_tree[49088];" | hasTree]
      smemDecl = if accT == FloatTy
                   then "    .shared .align 4 .b32 _s_warp[8];"
                   else "    .shared .align 8 .b64 _s_warp[8];"
      regDecls = treeSmemDecl ++
        [ smemDecl
        , "    .reg .u64 %rd<" ++ show (ptxRdN st) ++ ">;"
        , "    .reg .u32 %r<"  ++ show (ptxRN  st) ++ ">;"
        , "    .reg .f32 %f<"  ++ show (ptxFN  st) ++ ">;"
        , "    .reg .pred %p<" ++ show (ptxPN  st) ++ ">;"
        ]
  in unlines $
       [ ".visible .entry " ++ kName ++ "(" ++ paramDecls ++ ") {" ]
       ++ regDecls ++ reverse (ptxCode st) ++
       [ "}", "" ]
