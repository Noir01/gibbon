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
--     Memory (gibbon_cuda_rts.cuh), preserving host/device pointer identity
--     for RAN shortcuts, multi-chunk redirections, and indirections.

module Gibbon.Passes.CodegenCUDA
  ( codegenCUDAProg
  ) where

import qualified Data.List as L
import qualified Data.Map as M
import           Data.Maybe (listToMaybe, mapMaybe)
import qualified Data.Set as S
import           Text.Printf (printf)

import           Gibbon.Common
import qualified Gibbon.Language as GL
import           Gibbon.L2.Syntax (Multiplicity(..))
import           Gibbon.L4.Syntax
import           Gibbon.Passes.Codegen (harvestStructTys, makeName, rewriteReturns)

--------------------------------------------------------------------------------
-- * Public entrypoint

codegenCUDAProg :: Config -> Prog -> IO String
codegenCUDAProg cfg prg@(Prog info_tbl sym_tbl funs mtal) = do
  let init_fun_env = M.fromList
        [ (funName fn, (map snd (funArgs fn), funRetTy fn)) | fn <- funs ]
      sort_fns     = collectSortFns prg
      device_fns   = computeDeviceSafeFns funs sort_fns
      vec_loops    = M.fromList $ mapMaybe (\fn -> (funName fn,) <$> detectVectorLoop device_fns fn) funs
      dev_smem_fns = device_fns S.\\ M.keysSet vec_loops
      struct_tys   = L.nub $ uniqueDicts $ S.toList $ harvestStructTys prg

      (bodyStr, _) = runPassM cfg 0 $ do
        let structsStr = unlines (map emitStructDef struct_tys)
            enumStr    = emitGibTypesEnum info_tbl
            infoStr    = emitInitInfoTable info_tbl
            symStr     = emitInitSymTable sym_tbl
            protosStr  = unlines (concatMap (emitFunProto dev_smem_fns sort_fns vec_loops) funs)
        funsStrs <- mapM (emitFunDef init_fun_env dev_smem_fns sort_fns vec_loops) funs
        mainStr  <- emitMain cfg init_fun_env dev_smem_fns mtal
        pure $ unlines
          [ cudaHeader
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

cudaHeader :: String
cudaHeader = unlines
  [ "/* Gibbon CUDA GPU backend generated program. */"
  , ""
  , "#include \"gibbon_cuda_rts.cuh\""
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
-- * Self-recursion analysis & continuation-stack conversion (TCO + non-tail)

freeVarsTriv :: Triv -> S.Set Var
freeVarsTriv tr = case tr of
  VarTriv v    -> S.singleton v
  ProdTriv ts  -> S.unions (map freeVarsTriv ts)
  ProjTriv _ t -> freeVarsTriv t
  _            -> S.empty

freeVarsTail :: Tail -> S.Set Var
freeVarsTail = go
  where
    go tl = case tl of
      EndOfMain -> S.empty
      RetValsT ts -> S.unions (map freeVarsTriv ts)
      AssnValsT ls mb ->
        let uses = S.unions [ freeVarsTriv tr | (_, _, tr) <- ls ]
            defs = S.fromList [ v | (v, _, _) <- ls ]
        in uses `S.union` maybe S.empty (\b -> go b S.\\ defs) mb
      LetCallT _ bnds _ rnds b ->
        S.unions (map freeVarsTriv rnds) `S.union` (go b S.\\ S.fromList (map fst bnds))
      LetPrimCallT bnds _ rnds b ->
        S.unions (map freeVarsTriv rnds) `S.union` (go b S.\\ S.fromList (map fst bnds))
      LetTrivT (v, _, tr) b ->
        freeVarsTriv tr `S.union` S.delete v (go b)
      LetIfT bnds (tst, e1, e2) b ->
        freeVarsTriv tst `S.union` go e1 `S.union` go e2
        `S.union` (go b S.\\ S.fromList (map fst bnds))
      LetUnpackT bnds ptr b ->
        S.insert ptr (go b S.\\ S.fromList (map fst bnds))
      LetAllocT lhs vals b ->
        S.unions (map (freeVarsTriv . snd) vals) `S.union` S.delete lhs (go b)
      LetAvailT _ b -> go b
      IfT tst a b -> freeVarsTriv tst `S.union` go a `S.union` go b
      ErrT _ -> S.empty
      LetTimedT _ bnds t b ->
        go t `S.union` (go b S.\\ S.fromList (map fst bnds))
      Switch _ tr alts mb ->
        let ls = case alts of TagAlts xs -> map snd xs; IntAlts xs -> map snd xs
        in freeVarsTriv tr `S.union` S.unions (map go ls) `S.union` maybe S.empty go mb
      TailCall _ rnds -> S.unions (map freeVarsTriv rnds)
      Goto _ -> S.empty
      LetArenaT v b -> S.delete v (go b)

isTailSelfCall :: Var -> [(Var, Ty)] -> Var -> Tail -> Bool
isTailSelfCall fn bnds ratr (RetValsT retTrivs) =
  ratr == fn && map (VarTriv . fst) bnds == retTrivs
isTailSelfCall _ _ _ _ = False

-- | Check whether a function body contains at least one self-recursive tail call.
hasSelfTailCall :: Var -> Tail -> Bool
hasSelfTailCall fn = go
  where
    go tl = case tl of
      TailCall r _ -> r == fn
      LetCallT False bnds r _ bod
        | isTailSelfCall fn bnds r bod -> True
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

-- | Check whether a function body contains at least one non-tail self-recursive call.
hasNonTailSelfCall :: Var -> Tail -> Bool
hasNonTailSelfCall fn = go
  where
    go tl = case tl of
      LetCallT False bnds r _ bod
        | r == fn && not (isTailSelfCall fn bnds r bod) -> True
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

-- | Check whether a function body contains any self-call at all.
hasAnySelfCall :: Var -> Tail -> Bool
hasAnySelfCall fn = go
  where
    go tl = case tl of
      TailCall r _          -> r == fn
      LetCallT _ _ r _ b    -> r == fn || go b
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

-- | Ensure a non-tail self-recursive function can be safely converted to an
-- explicit continuation stack (no self-calls hidden inside LetIfT branches,
-- LetTimedT, async calls, or Goto loops).
canStackConvert :: Var -> Tail -> Bool
canStackConvert fn = go
  where
    go tl = case tl of
      EndOfMain             -> True
      RetValsT _            -> True
      AssnValsT _ mb        -> maybe True go mb
      LetCallT True _ r _ _ | r == fn -> False
      LetCallT _ _ _ _ b    -> go b
      LetPrimCallT _ _ _ b  -> go b
      LetTrivT _ b          -> go b
      LetIfT _ (_, a, c) b  -> not (hasAnySelfCall fn a) && not (hasAnySelfCall fn c) && go b
      LetUnpackT _ _ b      -> go b
      LetAllocT _ _ b       -> go b
      LetAvailT _ b         -> go b
      IfT _ a b             -> go a && go b
      ErrT _                -> True
      LetTimedT{}           -> False
      Switch _ _ alts mb    -> allAlts alts && maybe True go mb
      TailCall _ _          -> True
      Goto _                -> False
      LetArenaT _ b         -> go b
    allAlts (TagAlts ls) = all (go . snd) ls
    allAlts (IntAlts ls) = all (go . snd) ls

-- | Parameters passed identically at every self-recursive call site stay in
-- registers and never need to be saved on the continuation stack or copied on jumps.
computeInvariantParams :: Var -> [(Var, Ty)] -> Tail -> S.Set Var
computeInvariantParams fn params body =
  let paramNames = map fst params
      allSelfRnds = collectRnds body
      isInv (p, i) = all (\rnds -> length rnds > i && rnds !! i == VarTriv p) allSelfRnds
  in S.fromList [ p | (p, i) <- zip paramNames [0 :: Int ..], isInv (p, i) ]
  where
    collectRnds tl = case tl of
      TailCall r rnds       | r == fn -> [rnds]
      LetCallT _ _ r rnds b | r == fn -> rnds : collectRnds b
      LetCallT _ _ _ _ b    -> collectRnds b
      LetPrimCallT _ _ _ b  -> collectRnds b
      LetTrivT _ b          -> collectRnds b
      LetIfT _ (_, a, c) b  -> collectRnds a ++ collectRnds c ++ collectRnds b
      LetUnpackT _ _ b      -> collectRnds b
      LetAllocT _ _ b       -> collectRnds b
      LetAvailT _ b         -> collectRnds b
      IfT _ a b             -> collectRnds a ++ collectRnds b
      LetTimedT _ _ t b     -> collectRnds t ++ collectRnds b
      Switch _ _ alts mb    -> concatMap collectRnds (altTails alts) ++ maybe [] collectRnds mb
      LetArenaT _ b         -> collectRnds b
      AssnValsT _ mb        -> maybe [] collectRnds mb
      _                     -> []
    altTails (TagAlts ls) = map snd ls
    altTails (IntAlts ls) = map snd ls

data ContInfo = ContInfo
  { ciId   :: Int
  , ciPath :: [Int]
  , ciBnds :: [(Var, Ty)]
  , ciLive :: [(Var, Ty)]
  , ciBody :: Tail
  , ciVEnv :: VEnv
  }

data RecPlan = RecPlan
  { rpFn        :: Var
  , rpParams    :: [(Var, Ty)]
  , rpInvParams :: S.Set Var
  , rpMutParams :: S.Set Var
  , rpSiteMap   :: M.Map [Int] ContInfo
  , rpConts     :: [ContInfo]
  }

data RecMode
  = NoRec
  | TcoOnly Var [(Var, Ty)] (S.Set Var)
  | StackRec RecPlan

splitSwitchAlts :: Alts -> Maybe Tail -> ([(String, Tail)], Tail)
splitSwitchAlts alts mbDef = case mbDef of
  Just d  -> (normAlts alts, d)
  Nothing -> let xs = normAlts alts in (L.init xs, snd (last xs))

buildRecPlan :: Var -> [(Var, Ty)] -> Tail -> RecPlan
buildRecPlan fn params body =
  let mutPs = S.fromList (map fst params) S.\\ invPs
      (_, contsRev, siteMap) = go [] (M.fromList params) body (0, [], M.empty)
      conts = reverse contsRev
  in RecPlan fn params invPs mutPs siteMap conts
  where
    go path venv tl st@(nextId, acc, smap) = case tl of
      LetCallT False bnds r _ bod
        | r == fn && not (isTailSelfCall fn bnds r bod) ->
            let bndSet = S.fromList (map fst bnds)
                fv     = freeVarsTail bod S.\\ bndSet S.\\ invPs
                live   = [ (v, venv M.! v) | v <- S.toList fv, M.member v venv ]
                cVEnv  = M.fromList (bnds ++ live) `M.union` invEnv
                ci     = ContInfo nextId (0 : path) bnds live bod cVEnv
                st1    = (nextId + 1, ci : acc, M.insert path ci smap)
            in go (0 : path) cVEnv bod st1
      LetCallT _ bnds _ _ bod ->
        go (0 : path) (M.fromList bnds `M.union` venv) bod st
      LetPrimCallT bnds _ _ bod ->
        go (0 : path) (M.fromList bnds `M.union` venv) bod st
      LetTrivT (v, t, _) bod ->
        go (0 : path) (M.insert v t venv) bod st
      LetIfT bnds _ bod ->
        go (0 : path) (M.fromList bnds `M.union` venv) bod st
      LetUnpackT bnds _ bod ->
        go (0 : path) (M.fromList bnds `M.union` venv) bod st
      LetAllocT lhs _ bod ->
        go (0 : path) (M.insert lhs CursorTy venv) bod st
      LetAvailT _ bod ->
        go (0 : path) venv bod st
      LetArenaT v bod ->
        go (0 : path) (M.insert v ArenaTy venv) bod st
      AssnValsT ls (Just bod) ->
        go (0 : path) (M.fromList [(v, t) | (v, t, _) <- ls] `M.union` venv) bod st
      IfT _ con els ->
        let st1 = go (1 : path) venv con st
        in go (2 : path) venv els st1
      Switch _ _ alts mbDef ->
        let (casesList, defTail) = splitSwitchAlts alts mbDef
            st1 = foldl (\s ((_, t), i) -> go ((10 + i) : path) venv t s)
                        st (zip casesList [0 :: Int ..])
        in go (9 : path) venv defTail st1
      _ -> st

    invPs = computeInvariantParams fn params body
    invEnv = M.fromList [ (p, t) | (p, t) <- params, S.member p invPs ]

-- | Pick the primary packed-tree CursorTy parameter of a vector loop (if any),
-- skipping Gibbon's region-end cursor (`end_r*`).
pickTreeCursor :: [(Var, Ty)] -> Maybe Var
pickTreeCursor args = listToMaybe
  [ v | (v, CursorTy) <- args, not ("end_r" `L.isPrefixOf` fromVar v) ]

--------------------------------------------------------------------------------
-- * Function prototypes & definitions

emitFunProto :: S.Set Var -> S.Set Var -> M.Map Var VectorLoopSpec -> FunDecl -> [String]
emitFunProto devSmemFns sortFns vecLoops (FunDecl nam args retTy _ _) =
  let isDev  = S.member nam devSmemFns
      qual   = if isDev then "__host__ __device__ " else ""
      nam'   = if S.member nam sortFns then varAppend nam "_original" else nam
      basePs = [ emitTy t ++ " " ++ cidStr v | (v, t) <- args ]
      params = L.intercalate ", " (basePs ++ ["GibSmemCtx _gib_sctx" | isDev])
      mainP  = qual ++ emitTy retTy ++ " " ++ cidStr nam' ++ "(" ++ params ++ ");"
      sortP  = if S.member nam sortFns
               then ["int " ++ cidStr nam ++ "(const void *a, const void *b);"]
               else []
      kernP  = case M.lookup nam vecLoops of
                 Just vls ->
                   let hasTree = case pickTreeCursor args of Just _ -> True; Nothing -> False
                       kps = [ emitTy t ++ " " ++ (if v == vlsIdxParam vls then "_gib_start_idx" else cidStr v)
                             | (v, t) <- args ]
                             ++ ["size_t _gib_smem_len" | hasTree]
                   in ["__global__ void " ++ cidStr nam ++ "_cuda_kernel(" ++ L.intercalate ", " kps ++ ");"]
                 Nothing -> []
  in [mainP] ++ sortP ++ kernP

type VEnv = M.Map Var Ty
type FEnv = M.Map Var ([Ty], Ty)

emitFunDef :: FEnv -> S.Set Var -> S.Set Var -> M.Map Var VectorLoopSpec -> FunDecl -> PassM String
emitFunDef fenv devSmemFns sortFns vecLoops fd@(FunDecl nam args retTy tal _) = do
  let isDev  = S.member nam devSmemFns
      qual   = if isDev then "__host__ __device__ " else ""
      nam'   = if S.member nam sortFns then varAppend nam "_original" else nam
      basePs = [ emitTy t ++ " " ++ cidStr v | (v, t) <- args ]
      params = L.intercalate ", " (basePs ++ ["GibSmemCtx _gib_sctx" | isDev])
      venv   = M.fromList args

  case M.lookup nam vecLoops of
    Just vls -> do
      let mTree   = pickTreeCursor args
          hasTree = case mTree of Just _ -> True; Nothing -> False
          kps     = [ emitTy t ++ " " ++ (if v == vlsIdxParam vls then "_gib_start_idx" else cidStr v)
                    | (v, t) <- args ]
                    ++ ["size_t _gib_smem_len" | hasTree]
          idxS    = cidStr (vlsIdxParam vls)
          endS    = cidStr (vlsEndParam vls)
      kBody <- emitTail True True NoRec [] devSmemFns venv fenv sortFns (vlsStepTail vls) (ProdTy []) 4
      let smemSetup = case mTree of
            Just tc ->
              [ "    extern __shared__ __align__(16) char _gib_smem[];"
              , "    GibSmemCtx _gib_sctx = gib_smem_empty();"
              , "    if (_gib_smem_len > 0) {"
              , "        gib_cuda_smem_load(_gib_smem, " ++ cidStr tc ++ ", _gib_smem_len);"
              , "        _gib_sctx.base = " ++ cidStr tc ++ ";"
              , "        _gib_sctx.len  = _gib_smem_len;"
              , "        _gib_sctx.smem = _gib_smem;"
              , "    }"
              ]
            Nothing ->
              [ "    GibSmemCtx _gib_sctx = gib_smem_empty();" ]
          kernStr = unlines $
            [ "__global__ __launch_bounds__(256) void " ++ cidStr nam ++ "_cuda_kernel(" ++ L.intercalate ", " kps ++ ") {" ]
            ++ smemSetup ++
            [ "    GibInt " ++ idxS ++ " = _gib_start_idx + (GibInt)blockIdx.x * (GibInt)blockDim.x + (GibInt)threadIdx.x;"
            , "    if (" ++ idxS ++ " >= " ++ endS ++ ") return;"
            ] ++ kBody ++
            [ "}" ]

      cpuBody <- emitTail False True NoRec [] devSmemFns venv fenv sortFns (vlsStepTail vls) (ProdTy []) 8
      let smemArgDecl = case mTree of
            Just tc ->
              [ "        size_t _gib_smem_len = gib_cuda_smem_window(" ++ cidStr tc ++ ");"
              , "        size_t _gib_smem_bytes = _gib_smem_len > 0 ? ((_gib_smem_len + 15ULL) & ~15ULL) : 0;"
              ]
            Nothing ->
              [ "        size_t _gib_smem_bytes = 0;" ]
          callArgs = L.intercalate ", " ([ cidStr v | (v, _) <- args ] ++ ["_gib_smem_len" | hasTree])
          retExpr  = case vlsBaseRet vls of
                       [tr] -> emitTriv venv tr
                       ts   -> emitTy retTy ++ "{" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "}"
          hostStr  = unlines $
            [ emitTy retTy ++ " " ++ cidStr nam ++ "(" ++ params ++ ") {"
            , "    GibInt _gib_n = " ++ endS ++ " - " ++ idxS ++ ";"
            , "    if (_gib_n > 0 && _gib_n >= gib_cuda_get_threshold()) {"
            , "        gib_cuda_prefetch_all();"
            ] ++ smemArgDecl ++
            [ "        int _gib_bs = gib_cuda_get_block_size();"
            , "        int _gib_grid = (int)((_gib_n + _gib_bs - 1) / _gib_bs);"
            , "        " ++ cidStr nam ++ "_cuda_kernel<<<_gib_grid, _gib_bs, _gib_smem_bytes>>>(" ++ callArgs ++ ");"
            , "        gib_cuda_check(cudaGetLastError(), \"" ++ cidStr nam ++ "_cuda_kernel\");"
            , "        gib_cuda_check(cudaDeviceSynchronize(), \"" ++ cidStr nam ++ "_cuda_kernel\");"
            , "        " ++ idxS ++ " = " ++ endS ++ ";"
            , "        return " ++ retExpr ++ ";"
            , "    }"
            , "    for (; " ++ idxS ++ " < " ++ endS ++ "; " ++ idxS ++ "++) {"
            ] ++ cpuBody ++
            [ "    }"
            , "    return " ++ retExpr ++ ";"
            , "}"
            ]
      pure (kernStr ++ "\n" ++ hostStr)

    Nothing -> do
      let useStack = isDev && hasNonTailSelfCall nam tal && canStackConvert nam tal
          useTco   = not useStack && isDev && hasSelfTailCall nam tal
      fnStr <- if useStack
        then do
          let rp = buildRecPlan nam args tal
          emitStackRecFun qual nam' params retTy rp devSmemFns venv fenv sortFns tal
        else do
          let recMode = if useTco
                        then TcoOnly nam args (computeInvariantParams nam args tal)
                        else NoRec
          bodyLines <- emitTail isDev False recMode [] devSmemFns venv fenv sortFns tal retTy 4
          let tcoLabel = if useTco then ["__gib_tco_loop: ;"] else []
          pure $ unlines $
            [ qual ++ emitTy retTy ++ " " ++ cidStr nam' ++ "(" ++ params ++ ") {" ]
            ++ tcoLabel ++ bodyLines ++
            [ "}" ]
      sortStr <- if S.member nam sortFns
                 then pure ("\n" ++ emitSortWrapper fd)
                 else pure ""
      pure (fnStr ++ sortStr)

-- | Emit a non-tail self-recursive __host__ __device__ function as a zero-recursion
-- iterative state machine with a compact per-thread continuation stack.
emitStackRecFun :: String -> Var -> String -> Ty -> RecPlan
                -> S.Set Var -> VEnv -> FEnv -> S.Set Var -> Tail -> PassM String
emitStackRecFun qual nam' params retTy rp devSmemFns venv fenv sortFns tal = do
  let conts      = rpConts rp
      hasPayload = any (not . null . ciLive) conts
      multiCont  = length conts > 1
      unionFields =
        [ "        struct { "
          ++ L.intercalate " " [ emitTy t ++ " f" ++ show j ++ ";" | ((_, t), j) <- zip (ciLive ci) [0 :: Int ..] ]
          ++ " } c" ++ show (ciId ci) ++ ";"
        | ci <- conts, not (null (ciLive ci))
        ]
      stkDecl = if hasPayload
                then [ "    union {" ] ++ unionFields ++ [ "    } _gib_stk[GIB_CUDA_REC_STACK_DEPTH];" ]
                else []
      tagDecl = if multiCont
                then [ "    uint8_t _gib_tags[GIB_CUDA_REC_STACK_DEPTH];" ]
                else []
      recMode = StackRec rp

  mainBody <- emitTail True False recMode [] devSmemFns venv fenv sortFns tal retTy 4

  let emitContResume n ci = do
        let mutPs = rpMutParams rp
            bindVar (v, t) rhs =
              if S.member v mutPs
              then ind n ++ cidStr v ++ " = " ++ rhs ++ ";"
              else ind n ++ emitTy t ++ " " ++ cidStr v ++ " = " ++ rhs ++ ";"
            unpackRet = case ciBnds ci of
              [] -> []
              [(v, t)] -> case retTy of
                ProdTy [_] -> [bindVar (v, t) "_gib_ret.field0"]
                _          -> [bindVar (v, t) "_gib_ret"]
              bs -> [ bindVar (v, t) ("_gib_ret.field" ++ show i)
                    | ((v, t), i) <- zip bs [0 :: Int ..] ]
            restoreLive =
              [ bindVar (v, t) ("_gib_stk[_gib_sp].c" ++ show (ciId ci) ++ ".f" ++ show j)
              | ((v, t), j) <- zip (ciLive ci) [0 :: Int ..] ]
        cBody <- emitTail True False recMode (ciPath ci) devSmemFns (ciVEnv ci) fenv sortFns (ciBody ci) retTy n
        pure (unpackRet ++ restoreLive ++ cBody)

  dispatchLines <- case conts of
    [singleCi] -> emitContResume 4 singleCi
    _ -> do
      cases <- concat <$> mapM (\ci -> do
        ls <- emitContResume 12 ci
        pure $ [ "        case " ++ show (ciId ci) ++ ": {" ] ++ ls ++ [ "            break;", "        }" ]
        ) conts
      pure $ [ "    switch (_gib_tags[_gib_sp]) {" ] ++ cases ++ [ "    }" ]

  hostBody <- emitTail True False NoRec [] devSmemFns venv fenv sortFns tal retTy 4

  pure $ unlines $
    [ qual ++ emitTy retTy ++ " " ++ cidStr nam' ++ "(" ++ params ++ ") {"
    , "#ifdef __CUDA_ARCH__"
    ]
    ++ stkDecl ++ tagDecl ++
    [ "    int _gib_sp = 0;"
    , "    " ++ emitTy retTy ++ " _gib_ret;"
    , "__gib_rec_loop: ;"
    ] ++ mainBody ++
    [ "__gib_rec_ret: ;"
    , "    if (_gib_sp == 0) return _gib_ret;"
    , "    --_gib_sp;"
    ] ++ dispatchLines ++
    [ "    return _gib_ret;"
    , "#else"
    ] ++ hostBody ++
    [ "#endif"
    , "}"
    ]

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

emitMain :: Config -> FEnv -> S.Set Var -> Maybe MainExp -> PassM String
emitMain _cfg fenv devSmemFns mtal = do
  body <- case mtal of
            Just (PrintExp t) -> emitTail False False NoRec [] devSmemFns M.empty fenv S.empty t IntTy 4
            Nothing           -> pure []
  pure $ unlines $
    [ "int main(int argc, char **argv) {"
    , "    gib_cuda_init_once();"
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

emitRecJump :: VEnv -> [(Var, Ty)] -> S.Set Var -> [Triv] -> String -> Int -> [String]
emitRecJump venv params invPs rnds lbl n =
  let mutTriples = [ (p, t, r, i)
                   | ((p, t), r, i) <- zip3 params rnds [0 :: Int ..]
                   , not (S.member p invPs) ]
      tmps = [ ind (n+4) ++ emitTy t ++ " _rec_" ++ show i ++ " = " ++ emitTriv venv r ++ ";"
             | (_p, t, r, i) <- mutTriples ]
      asns = [ ind (n+4) ++ cidStr p ++ " = _rec_" ++ show i ++ ";"
             | (p, _t, _r, i) <- mutTriples ]
  in [ind n ++ "{"] ++ tmps ++ asns ++ [ind (n+4) ++ "goto " ++ lbl ++ ";", ind n ++ "}"]

emitReturn :: RecMode -> Bool -> Bool -> VEnv -> Ty -> [Triv] -> Int -> [String]
emitReturn recMode isDev isVoidLoop venv retTy ts n =
  let retStmt expr = case recMode of
        StackRec _ -> [ind n ++ "_gib_ret = " ++ expr ++ ";", ind n ++ "goto __gib_rec_ret;"]
        _          -> [ind n ++ "return " ++ expr ++ ";"]
  in case ts of
       [] ->
         if isVoidLoop
         then if isDev then [ind n ++ "return;"] else []
         else retStmt "0"
       [tr] -> case retTy of
         ProdTy []  -> retStmt "0"
         ProdTy [_] -> retStmt (emitTy retTy ++ "{" ++ emitTriv venv tr ++ "}")
         _          -> retStmt (emitTriv venv tr)
       _ ->
         retStmt (emitTy retTy ++ "{" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "}")

emitTail :: Bool -> Bool -> RecMode -> [Int] -> S.Set Var -> VEnv -> FEnv -> S.Set Var -> Tail -> Ty -> Int -> PassM [String]
emitTail isDev isVoidLoop recMode path devSmemFns venv fenv sortFns tl retTy n = case tl of
  EndOfMain -> pure []

  RetValsT ts ->
    pure (emitReturn recMode isDev isVoidLoop venv retTy ts n)

  AssnValsT ls mb -> do
    let assns = [ ind n ++ cidStr vr ++ " = " ++ emitTriv venv tr ++ ";" | (vr, _ty, tr) <- ls ]
    case mb of
      Just bod -> do
        let venv' = M.fromList [(v, t) | (v, t, _) <- ls] `M.union` venv
        bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
        pure (assns ++ bod')
      Nothing -> pure assns

  TailCall fn rnds ->
    case recMode of
      TcoOnly tcoFn tcoParams invPs | fn == tcoFn ->
        pure (emitRecJump venv tcoParams invPs rnds "__gib_tco_loop" n)
      StackRec rp | fn == rpFn rp ->
        pure (emitRecJump venv (rpParams rp) (rpInvParams rp) rnds "__gib_rec_loop" n)
      StackRec _ ->
        let smemArg = if S.member fn devSmemFns
                      then [if isDev then "_gib_sctx" else "gib_smem_empty()"]
                      else []
            argsStr = L.intercalate ", " (map (emitTriv venv) rnds ++ smemArg)
        in pure [ ind n ++ "_gib_ret = " ++ cidStr fn ++ "(" ++ argsStr ++ ");"
                , ind n ++ "goto __gib_rec_ret;" ]
      _ ->
        let smemArg = if S.member fn devSmemFns
                      then [if isDev then "_gib_sctx" else "gib_smem_empty()"]
                      else []
            argsStr = L.intercalate ", " (map (emitTriv venv) rnds ++ smemArg)
        in pure [ind n ++ "return " ++ cidStr fn ++ "(" ++ argsStr ++ ");"]

  Goto lbl ->
    pure [ind n ++ "goto " ++ cidStr lbl ++ ";"]

  ErrT s ->
    if isDev
    then pure [ind n ++ "gib_cuda_trap(" ++ show s ++ ");"]
    else pure [ind n ++ "printf(\"%s\\n\", " ++ show s ++ ");", ind n ++ "exit(1);"]

  IfT tst con els -> do
    c' <- emitTail isDev isVoidLoop recMode (1 : path) devSmemFns venv fenv sortFns con retTy (n + 4)
    e' <- emitTail isDev isVoidLoop recMode (2 : path) devSmemFns venv fenv sortFns els retTy (n + 4)
    pure $ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ c' ++
           [ind n ++ "} else {"] ++ e' ++ [ind n ++ "}"]

  LetTrivT (vr, rty, rhs) bod -> do
    let venv' = M.insert vr rty venv
    bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
    pure $ (ind n ++ emitTy rty ++ " " ++ cidStr vr ++ " = (" ++ emitTy rty ++ ")(" ++ emitTriv venv rhs ++ ");") : bod'

  LetArenaT vr bod -> do
    bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv fenv sortFns bod retTy n
    pure $ (ind n ++ "GibArena* " ++ cidStr vr ++ " = gib_alloc_arena();") : bod'

  LetAllocT lhs vals bod -> do
    let sTy = emitTy (ProdTy (map fst vals))
        venv' = M.insert lhs CursorTy venv
        allocLine = ind n ++ "GibPtr " ++ cidStr lhs ++ " = (GibPtr)gib_alloc(sizeof(" ++ sTy ++ "));"
        initLines =
          [ ind n ++ "((" ++ sTy ++ "*)" ++ cidStr lhs ++ ")->field" ++ show ix ++ " = " ++ emitTriv venv trv ++ ";"
          | (ix, (_t, trv)) <- zip [0 :: Int ..] vals ]
    bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
    pure (allocLine : initLines ++ bod')

  LetAvailT _ bod ->
    emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv fenv sortFns bod retTy n

  LetUnpackT bs scrt bod -> do
    let sTy = emitTy (ProdTy (map snd bs))
        binds =
          [ ind n ++ emitTy t ++ " " ++ cidStr v ++ " = ((" ++ sTy ++ "*)" ++ cidStr scrt ++ ")->field" ++ show i ++ ";"
          | (i, (v, t)) <- zip [0 :: Int ..] bs ]
        venv' = M.fromList bs `M.union` venv
    bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
    pure (binds ++ bod')

  LetIfT bnds (e0, e1, e2) bod -> do
    let decls = [ ind n ++ emitTy t ++ " " ++ cidStr v ++ ";" | (v, t) <- bnds ]
        e1'   = rewriteReturns e1 bnds
        e2'   = rewriteReturns e2 bnds
        venv' = M.fromList bnds `M.union` venv
    e1Lines <- emitTail isDev isVoidLoop NoRec [] devSmemFns venv' fenv sortFns e1' retTy (n + 4)
    e2Lines <- emitTail isDev isVoidLoop NoRec [] devSmemFns venv' fenv sortFns e2' retTy (n + 4)
    bod'    <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
    pure $ decls ++
           [ind n ++ "if (" ++ emitTriv venv e0 ++ ") {"] ++ e1Lines ++
           [ind n ++ "} else {"] ++ e2Lines ++ [ind n ++ "}"] ++ bod'

  LetTimedT flg bnds rhs bod -> do
    let decls = [ ind n ++ emitTy t ++ " " ++ cidStr v ++ ";" | (v, t) <- bnds ]
        rhs'  = rewriteReturns rhs bnds
        venv' = M.fromList bnds `M.union` venv
    rhsLines <- emitTail isDev isVoidLoop NoRec [] devSmemFns venv' fenv sortFns rhs' retTy (n + 4)
    bod'     <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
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
    let (casesList, defTail) = splitSwitchAlts alts mbDef
    caseLines <- concat <$> mapM (\((lblStr, t), i) -> do
      ls <- emitTail isDev isVoidLoop recMode ((10 + i) : path) devSmemFns venv fenv sortFns t retTy (n + 8)
      pure $ [ind (n+4) ++ "case " ++ lblStr ++ ": {"] ++ ls ++ [ind (n+8) ++ "break;", ind (n+4) ++ "}"]
      ) (zip casesList [0 :: Int ..])
    defLines <- emitTail isDev isVoidLoop recMode (9 : path) devSmemFns venv fenv sortFns defTail retTy (n + 8)
    pure $ [ ind n ++ cidStr lbl ++ ": ;"
           , ind n ++ "switch (" ++ emitTriv venv tr ++ ") {"
           ] ++ caseLines ++
           [ ind (n+4) ++ "default: {" ] ++ defLines ++
           [ ind (n+8) ++ "break;", ind (n+4) ++ "}", ind n ++ "}" ]

  LetCallT False bnds ratr rnds bod
    | TcoOnly tcoFn tcoParams invPs <- recMode
    , isTailSelfCall tcoFn bnds ratr bod ->
        pure (emitRecJump venv tcoParams invPs rnds "__gib_tco_loop" n)
    | StackRec rp <- recMode
    , isTailSelfCall (rpFn rp) bnds ratr bod ->
        pure (emitRecJump venv (rpParams rp) (rpInvParams rp) rnds "__gib_rec_loop" n)
    | StackRec rp <- recMode
    , ratr == rpFn rp ->
        let ci = rpSiteMap rp M.! path
            multiCont = length (rpConts rp) > 1
            guardLine = ind n ++ "if (_gib_sp >= GIB_CUDA_REC_STACK_DEPTH) { gib_cuda_trap(\"GPU recursion stack overflow\"); }"
            tagLine   = [ ind n ++ "_gib_tags[_gib_sp] = " ++ show (ciId ci) ++ ";" | multiCont ]
            saveLines = [ ind n ++ "_gib_stk[_gib_sp].c" ++ show (ciId ci) ++ ".f" ++ show j ++ " = " ++ cidStr v ++ ";"
                        | ((v, _t), j) <- zip (ciLive ci) [0 :: Int ..] ]
            pushLine  = ind n ++ "_gib_sp++;"
            jumpLines = emitRecJump venv (rpParams rp) (rpInvParams rp) rnds "__gib_rec_loop" n
        in pure ([guardLine] ++ tagLine ++ saveLines ++ [pushLine] ++ jumpLines)

  LetCallT _async bnds ratr rnds bod -> do
    let smemArg = if S.member ratr devSmemFns
                  then [if isDev then "_gib_sctx" else "gib_smem_empty()"]
                  else []
        argsStr = L.intercalate ", " $
          if S.member ratr sortFns
          then map (\r -> "&" ++ emitTriv venv r) rnds
          else map (emitTriv venv) rnds ++ smemArg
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
    bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
    pure (pre ++ bod')

  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim isDev venv fenv sortFns bnds prm rnds n
    bod' <- emitTail isDev isVoidLoop recMode (0 : path) devSmemFns venv' fenv sortFns bod retTy n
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
emitPrim isDev venv _fenv _sortFns bnds prm rnds n =
  let sctx = if isDev then "_gib_sctx" else "gib_smem_empty()"
      binop op =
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
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = gib_cuda_expll(" ++ emitTriv venv l ++ ", " ++ emitTriv venv r ++ ");"]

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
      pure [ ind n ++ "gib_cuda_write_tag(" ++ cidStr cur ++ ", " ++ emitTriv venv t ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + 1;" ]

    ReadTag -> let [(tagV, _), (curV, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ "GibPackedTag " ++ cidStr tagV ++ " = gib_cuda_read_tag(" ++ cidStr cur ++ ", " ++ sctx ++ ");"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + 1;" ]

    WriteScalar s -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds; fn = writeScalarFn s in
      pure [ ind n ++ fn ++ "(" ++ cidStr cur ++ ", " ++ emitTriv venv val ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy (scalarToTy s) ++ ");" ]

    ReadScalar s -> let [(valV, valTy), (curV, _)] = bnds; [VarTriv cur] = rnds; fn = readScalarFn s in
      pure [ ind n ++ emitTy valTy ++ " " ++ cidStr valV ++ " = " ++ fn ++ "(" ++ cidStr cur ++ ", " ++ sctx ++ ");"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy (scalarToTy s) ++ ");" ]

    ReadCursor -> let [(next, _), (afternext, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ "GibCursor " ++ cidStr next ++ " = gib_cuda_read_cursor(" ++ cidStr cur ++ ", " ++ sctx ++ ");"
           , ind n ++ "GibCursor " ++ cidStr afternext ++ " = " ++ cidStr cur ++ " + 8;" ]

    WriteCursor -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_cuda_write_cursor(" ++ cidStr cur ++ ", " ++ emitTriv venv val ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + 8;" ]

    TagCursor -> do
      let [(taggedV, _)] = bnds; [VarTriv a, VarTriv b] = rnds
      off <- gensym "offset"
      pure [ ind n ++ "uint16_t " ++ cidStr off ++ " = (uint16_t)(" ++ cidStr b ++ " - " ++ cidStr a ++ ");"
           , ind n ++ "uintptr_t " ++ cidStr taggedV ++ " = GIB_STORE_TAG(" ++ cidStr a ++ ", " ++ cidStr off ++ ");" ]

    ReadTaggedCursor -> do
      let [(next, _), (afternext, _), (tag, _)] = bnds; [VarTriv cur] = rnds
      tg <- gensym "tagged_tmpcur"
      pure [ ind n ++ "uintptr_t " ++ cidStr tg ++ " = gib_cuda_read_tagged_cursor(" ++ cidStr cur ++ ", " ++ sctx ++ ");"
           , ind n ++ "GibCursor " ++ cidStr next ++ " = (GibCursor)GIB_UNTAG(" ++ cidStr tg ++ ");"
           , ind n ++ "GibCursor " ++ cidStr afternext ++ " = " ++ cidStr cur ++ " + 8;"
           , ind n ++ "uint16_t " ++ cidStr tag ++ " = GIB_GET_TAG(" ++ cidStr tg ++ ");" ]

    WriteTaggedCursor -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_cuda_write_tagged_cursor(" ++ cidStr cur ++ ", (uintptr_t)(" ++ emitTriv venv val ++ "));"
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

    -- ---- Vectors (device-compatible via gib_cuda_vector_*) ----
    VAllocP elty -> let [(outV, _)] = bnds; [i] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_alloc(" ++ emitTriv venv i ++ ", sizeof(" ++ emitTy elty ++ "));" ]

    VFreeP _  -> let [v] = rnds in pure [ ind n ++ "gib_vector_free(" ++ emitTriv venv v ++ ");" ]
    VFree2P _ -> let [v] = rnds in pure [ ind n ++ "gib_free(" ++ emitTriv venv v ++ ");" ]

    VLengthP _ -> let [(v, _)] = bnds; [VarTriv ls] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = gib_cuda_vector_length(" ++ cidStr ls ++ ");" ]

    VNthP elty -> do
      let [(outV, _)] = bnds; [VarTriv ls, i] = rnds
      tmp <- gensym "vtmp"
      pure [ ind n ++ emitTy elty ++ " *" ++ cidStr tmp ++ " = (" ++ emitTy elty ++ "*)gib_cuda_vector_nth(" ++ cidStr ls ++ ", " ++ emitTriv venv i ++ ");"
           , ind n ++ emitTy elty ++ " " ++ cidStr outV ++ " = *" ++ cidStr tmp ++ ";" ]

    InplaceVUpdateP elty -> do
      let [(outV, _)] = bnds; [VarTriv ls, i, x] = rnds
      tmp <- gensym "vupd"
      pure [ ind n ++ emitTy elty ++ " " ++ cidStr tmp ++ " = " ++ emitTriv venv x ++ ";"
           , ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_cuda_vector_inplace_update(" ++ cidStr ls ++ ", " ++ emitTriv venv i ++ ", &" ++ cidStr tmp ++ ");" ]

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
readScalarFn IntS   = "gib_cuda_read_int"
readScalarFn FloatS = "gib_cuda_read_float"
readScalarFn CharS  = "gib_cuda_read_char"
readScalarFn BoolS  = "gib_cuda_read_bool"
readScalarFn SymS   = "gib_cuda_read_sym"

writeScalarFn :: Scalar -> String
writeScalarFn IntS   = "gib_cuda_write_int"
writeScalarFn FloatS = "gib_cuda_write_float"
writeScalarFn CharS  = "gib_cuda_write_char"
writeScalarFn BoolS  = "gib_cuda_write_bool"
writeScalarFn SymS   = "gib_cuda_write_sym"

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
