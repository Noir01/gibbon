{-# OPTIONS_GHC -fno-warn-name-shadowing #-}
{-# OPTIONS_GHC -Wno-type-defaults #-}

-- | GPU-oriented Tree Layout CUDA Backend (--cuda-layout).
--
-- Instead of executing GPU kernels directly over Gibbon's unaligned, DFS-packed
-- byte buffers with 64-bit RAN cursors, this backend:
--   1. Analyzes recursive algebraic tree datatypes from L4's InfoTable.
--   2. Automatically generates host packed-to-GPU-layout transcoders supporting
--      five GPU-oriented tree layouts (selectable via GIBBON_GPU_LAYOUT):
--        * eytzinger : Implicit-index complete-tree BFS (left=2i+1, right=2i+2,
--                      zero child index storage, automatic fallback to bfs-aos)
--        * bfs-aos   : BFS level-order 16-byte-aligned compact AoS (32-bit indices)
--        * bfs-soa   : BFS level-order Structure-of-Arrays (per-field 16B aligned)
--        * veb       : Blocked-BFS (van Emde Boas style, height-4 micro-trees)
--        * dfs-aos   : DFS preorder aligned AoS (ablation baseline)
--   3. Uploads the flat GPU tree into explicit device memory (cudaMalloc +
--      cudaMemcpy) and stages the hot top BFS/Eytzinger levels in __shared__
--      SRAM with vectorized 128-bit __ldg() fallback for deeper nodes.
--   4. Lowers both tail-recursive traversals (e.g. decision trees) AND non-tail
--      two-child branch-and-bound traversals (e.g. 3D k-d tree nearest-neighbor
--      search) to zero-recursion stackless iterative GPU loops.

module Gibbon.Passes.CodegenCUDALayout
  ( codegenCUDALayoutProg
  ) where

import qualified Data.List as L
import qualified Data.Map as M
import           Data.Maybe (listToMaybe, mapMaybe)
import qualified Data.Set as S
import           Text.Printf (printf)

import           Gibbon.Common
import qualified Gibbon.Language as GL
import           Gibbon.L2.Syntax (Multiplicity(..))
import qualified Gibbon.L3.Syntax as L3
import           Gibbon.L4.Syntax
import           Gibbon.Passes.Codegen (harvestStructTys, makeName, rewriteReturns)

--------------------------------------------------------------------------------
-- * Public entrypoint

codegenCUDALayoutProg :: Config -> Prog -> IO String
codegenCUDALayoutProg cfg prg@(Prog info_tbl sym_tbl funs mtal) = do
  let init_fun_env = M.fromList
        [ (funName fn, (map snd (funArgs fn), funRetTy fn)) | fn <- funs ]
      sort_fns     = collectSortFns prg
      device_fns   = computeDeviceSafeFns funs sort_fns
      gpu_trees    = analyzeGpuTreeTypes info_tbl
      flat_fns     = M.fromList $ mapMaybe (\fn -> (funName fn,) <$> detectFlatTreeFn gpu_trees device_fns fn) funs
      vec_loops    = M.fromList $ mapMaybe (\fn -> (funName fn,) <$> detectVectorLoop device_fns flat_fns fn) funs
      struct_tys   = L.nub $ uniqueDicts $ S.toList $ harvestStructTys prg

      (bodyStr, _) = runPassM cfg 0 $ do
        let structsStr  = unlines (map emitStructDef struct_tys)
            enumStr     = emitGibTypesEnum info_tbl
            infoStr     = emitInitInfoTable info_tbl
            symStr      = emitInitSymTable sym_tbl
            gpuTreesStr = unlines (map emitGpuTreeType (M.elems gpu_trees))
            protosStr   = unlines (concatMap (emitFunProto device_fns sort_fns vec_loops) funs)
        flatFnsStrs <- mapM (emitFlatTreeFn init_fun_env gpu_trees flat_fns sort_fns) (M.elems flat_fns)
        funsStrs    <- mapM (emitFunDef init_fun_env device_fns gpu_trees flat_fns sort_fns vec_loops) funs
        mainStr     <- emitMain cfg init_fun_env mtal
        pure $ unlines
          [ cudaHeader
          , "// ---- Product Structs ----"
          , structsStr
          , "// ---- Datatype Info & Symbol Tables ----"
          , enumStr
          , infoStr
          , symStr
          , "// ---- GPU-Oriented Tree Layouts & Auto-Generated Transcoders ----"
          , gpuTreesStr
          , "// ---- Function Prototypes ----"
          , protosStr
          , "// ---- Flat Indexed GPU Tree Traversal Functions ----"
          , unlines flatFnsStrs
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
  [ "/* Gibbon GPU-Oriented Tree Layout CUDA backend generated program. */"
  , ""
  , "#include \"gibbon_cuda_layout_rts.cuh\""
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
-- * GPU Tree Datatype Analysis (from L4 InfoTable)

data GpuScalarKind = GSInt | GSFloat | GSChar | GSSym | GSBool
  deriving (Show, Eq, Ord)

data GpuConDesc = GpuConDesc
  { gcdTag        :: GL.Tag
  , gcdShortcuts  :: Int
  , gcdScalars    :: [(GpuScalarKind, String)] -- ^ (kind, slot field name e.g. "i0", "f2")
  , gcdNumPacked  :: Int
  } deriving (Show, Eq)

data GpuTreeDesc = GpuTreeDesc
  { gtdTyCon    :: GL.TyCon
  , gtdMaxArity :: Int
  , gtdNInt     :: Int
  , gtdNFloat   :: Int
  , gtdNChar    :: Int
  , gtdNSym     :: Int
  , gtdNBool    :: Int
  , gtdCons     :: M.Map GL.Tag GpuConDesc
  } deriving (Show, Eq)

l3ScalarKind :: L3.Ty3 -> Maybe GpuScalarKind
l3ScalarKind ty = case ty of
  L3.IntTy   -> Just GSInt
  L3.FloatTy -> Just GSFloat
  L3.CharTy  -> Just GSChar
  L3.SymTy   -> Just GSSym
  L3.BoolTy  -> Just GSBool
  _          -> Nothing

scalarToKind :: L3.Scalar -> GpuScalarKind
scalarToKind s = case s of
  L3.IntS   -> GSInt
  L3.FloatS -> GSFloat
  L3.CharS  -> GSChar
  L3.SymS   -> GSSym
  L3.BoolS  -> GSBool

kindPrefix :: GpuScalarKind -> String
kindPrefix k = case k of
  GSInt   -> "i"
  GSFloat -> "f"
  GSChar  -> "ch"
  GSSym   -> "sy"
  GSBool  -> "b"

kindCTy :: GpuScalarKind -> String
kindCTy k = case k of
  GSInt   -> "GibInt"
  GSFloat -> "GibFloat"
  GSChar  -> "GibChar"
  GSSym   -> "GibSym"
  GSBool  -> "GibBool"

kindReadFn :: GpuScalarKind -> String
kindReadFn k = case k of
  GSInt   -> "gib_cuda_read_int"
  GSFloat -> "gib_cuda_read_float"
  GSChar  -> "gib_cuda_read_char"
  GSSym   -> "gib_cuda_read_sym"
  GSBool  -> "gib_cuda_read_bool"

kindBytes :: GpuScalarKind -> Int
kindBytes k = case k of
  GSInt   -> 8
  GSFloat -> 4
  GSChar  -> 4
  GSSym   -> 2
  GSBool  -> 1

-- | Analyze InfoTable and build GPU tree descriptors for all recursive
-- scalar-plus-self-packed tree datatypes.
analyzeGpuTreeTypes :: InfoTable -> M.Map GL.TyCon GpuTreeDesc
analyzeGpuTreeTypes info_tbl =
  M.fromList $ mapMaybe analyzeOne (M.toList info_tbl)
  where
    analyzeOne (tc, dcMap) = do
      let dcs = L.sortOn dcon_tag (M.elems dcMap)
      conDescs <- mapM (analyzeCon tc) dcs
      let maxArity = maximum (0 : map gcdNumPacked conDescs)
      if maxArity < 1 || maxArity > 4
        then Nothing
        else do
          let countK k cd = length [ () | (sk, _) <- gcdScalars cd, sk == k ]
              nInt   = maximum (0 : map (countK GSInt) conDescs)
              nFloat = maximum (0 : map (countK GSFloat) conDescs)
              nChar  = maximum (0 : map (countK GSChar) conDescs)
              nSym   = maximum (0 : map (countK GSSym) conDescs)
              nBool  = maximum (0 : map (countK GSBool) conDescs)
              conMap = M.fromList [ (gcdTag cd, cd) | cd <- conDescs ]
          Just (tc, GpuTreeDesc tc maxArity nInt nFloat nChar nSym nBool conMap)

    analyzeCon tc DataConInfo{dcon_tag, field_tys} =
      go 0 [] 0 M.empty field_tys
      where
        go scs accS nP _ [] =
          Just (GpuConDesc dcon_tag scs (reverse accS) nP)
        go scs accS nP cnts (ty:rest) = case ty of
          L3.CursorTy -> go (scs + 1) accS nP cnts rest
          L3.PackedTy childTc _
            | childTc == tc -> go scs accS (nP + 1) cnts rest
            | otherwise     -> Nothing
          _ -> case l3ScalarKind ty of
            Just sk ->
              let idx = M.findWithDefault 0 sk cnts
                  slot = kindPrefix sk ++ show idx
              in go scs ((sk, slot) : accS) nP (M.insert sk (idx + 1) cnts) rest
            Nothing -> Nothing

-- | All scalar field (CType, fieldName) pairs in largest-to-smallest order.
gpuTreeScalarFields :: GpuTreeDesc -> [(String, String, Int)]
gpuTreeScalarFields gtd =
     [ ("GibInt",   "i"  ++ show k, 8) | k <- [0 .. gtdNInt gtd - 1] ]
  ++ [ ("GibFloat", "f"  ++ show k, 4) | k <- [0 .. gtdNFloat gtd - 1] ]
  ++ [ ("GibChar",  "ch" ++ show k, 4) | k <- [0 .. gtdNChar gtd - 1] ]
  ++ [ ("GibSym",   "sy" ++ show k, 2) | k <- [0 .. gtdNSym gtd - 1] ]
  ++ [ ("GibBool",  "b"  ++ show k, 1) | k <- [0 .. gtdNBool gtd - 1] ]

-- | Emit GPU structs, SoA container, packed-to-GPU transcoder, and cache for one TyCon.
emitGpuTreeType :: GpuTreeDesc -> String
emitGpuTreeType gtd =
  let tc       = gtdTyCon gtd
      arity    = gtdMaxArity gtd
      sFields  = gpuTreeScalarFields gtd
      childFlds = [ ("int32_t", "c" ++ show k, 4) | k <- [0 .. arity - 1] ]
      aosFields = sFields ++ childFlds ++ [("uint8_t", "tag", 1)]
      eytzFields = sFields ++ [("uint8_t", "tag", 1)]
      soaBytesPerNode = sum [ sz | (_, _, sz) <- aosFields ]
      flatStruct = "GibFlatNode_" ++ tc
      eytzStruct = "GibEytzNode_" ++ tc
      soaStruct  = "GibGpuSoA_" ++ tc
      treeStruct = "GibGpuTree_" ++ tc
      rawStruct  = "GibRawTree_" ++ tc
      parseFn    = "gib_parse_packed_" ++ tc
      convFn     = "gib_convert_" ++ tc ++ "_to_gpu"

      emitStructDecl name flds = unlines $
        [ "struct alignas(16) " ++ name ++ " {" ]
        ++ [ "    " ++ cty ++ " " ++ fn ++ ";" | (cty, fn, _) <- flds ]
        ++ [ "};" ]

      emitSoADecl = unlines $
        [ "struct " ++ soaStruct ++ " {" ]
        ++ [ "    " ++ cty ++ " *" ++ fn ++ ";" | (cty, fn, _) <- aosFields ]
        ++ [ "};" ]

      emitTreeDecl = unlines
        [ "struct " ++ treeStruct ++ " {"
        , "    GibGpuLayoutMode actual_mode;"
        , "    int32_t n_nodes;"
        , "    int32_t smem_nodes;"
        , "    int32_t max_depth;"
        , "    const " ++ flatStruct ++ " *d_aos;"
        , "    const " ++ eytzStruct ++ " *d_eytz;"
        , "    " ++ soaStruct ++ " d_soa;"
        , "};"
        ]

      emitRawDecl = unlines
        [ "struct " ++ rawStruct ++ " {"
        , "    " ++ flatStruct ++ " *nodes;"
        , "    int32_t *children;"
        , "    int32_t count;"
        , "    int32_t cap;"
        , "};"
        , "static inline int32_t " ++ rawStruct ++ "_push(" ++ rawStruct ++ " *r) {"
        , "    if (r->count >= r->cap) {"
        , "        int32_t ncap = r->cap == 0 ? 1024 : r->cap * 2;"
        , "        r->nodes = (" ++ flatStruct ++ " *)realloc(r->nodes, (size_t)ncap * sizeof(" ++ flatStruct ++ "));"
        , "        r->children = (int32_t *)realloc(r->children, (size_t)ncap * " ++ show arity ++ " * sizeof(int32_t));"
        , "        r->cap = ncap;"
        , "    }"
        , "    int32_t id = r->count++;"
        , "    memset(&r->nodes[id], 0, sizeof(" ++ flatStruct ++ "));"
        , "    for (int k = 0; k < " ++ show arity ++ "; k++) {"
        , "        r->children[id * " ++ show arity ++ " + k] = -1;"
        , "    }"
        , "    return id;"
        , "}"
        ]

      emitParseCase GpuConDesc{gcdTag, gcdShortcuts, gcdScalars, gcdNumPacked} =
        let skipRan = if gcdShortcuts > 0
                      then ["            p += " ++ show (8 * gcdShortcuts) ++ ";"]
                      else []
            readScs = concatMap (\(sk, slot) ->
              [ "            nd." ++ slot ++ " = " ++ kindReadFn sk ++ "(p);"
              , "            p += " ++ show (kindBytes sk) ++ ";"
              ]) gcdScalars
            readKids = concatMap (\k ->
              [ "            { int32_t _cid = -1; p = " ++ parseFn ++ "(p, raw, &_cid);"
              , "              raw->children[id * " ++ show arity ++ " + " ++ show k ++ "] = _cid; }"
              ]) [0 .. gcdNumPacked - 1]
        in unlines $
          [ "        case " ++ show gcdTag ++ ": {"
          , "            " ++ flatStruct ++ " nd; memset(&nd, 0, sizeof(nd));"
          , "            nd.tag = " ++ show gcdTag ++ ";"
          ] ++ skipRan ++ readScs ++
          [ "            raw->nodes[id] = nd;"
          ] ++ readKids ++
          [ "            return _has_indir ? _after_indir : p;"
          , "        }"
          ]

      emitParser = unlines $
        [ "static GibCursor " ++ parseFn ++ "(GibCursor p, " ++ rawStruct ++ " *raw, int32_t *out_id) {"
        , "    while (*(const GibPackedTag *)p == GIB_REDIRECTION_TAG) {"
        , "        p = (GibCursor)GIB_UNTAG(gib_cuda_read_uintptr(p + 1));"
        , "    }"
        , "    bool _has_indir = false;"
        , "    GibCursor _after_indir = NULL;"
        , "    if (*(const GibPackedTag *)p == GIB_INDIRECTION_TAG) {"
        , "        _has_indir = true;"
        , "        _after_indir = p + 1 + sizeof(GibTaggedPtr);"
        , "        p = gib_host_resolve_indirs(p);"
        , "    }"
        , "    GibPackedTag tag = gib_cuda_read_tag(p);"
        , "    p += 1;"
        , "    int32_t id = " ++ rawStruct ++ "_push(raw);"
        , "    *out_id = id;"
        , "    switch (tag) {"
        ] ++ map emitParseCase (M.elems (gtdCons gtd)) ++
        [ "        default:"
        , "            fprintf(stderr, \"[gibbon-cuda-layout] Unknown tag %d while converting " ++ tc ++ "\\n\", (int)tag);"
        , "            exit(1);"
        , "    }"
        , "}"
        ]

      -- Copy scalar fields from src node to eytz node
      copyEytzScalars = unlines
        [ "            en." ++ fn ++ " = raw.nodes[old_id]." ++ fn ++ ";"
        | (_, fn, _) <- sFields ++ [("uint8_t", "tag", 1)] ]

      -- Build SoA host arrays & cudaMemcpy
      buildSoA = unlines $
        [ "        " ++ soaStruct ++ " d_soa; memset(&d_soa, 0, sizeof(d_soa));" ]
        ++ concatMap (\(cty, fn, _) ->
          [ "        {"
          , "            " ++ cty ++ " *h_" ++ fn ++ " = (" ++ cty ++ " *)malloc((size_t)n * sizeof(" ++ cty ++ "));"
          , "            for (int32_t i = 0; i < n; i++) h_" ++ fn ++ "[i] = h_aos[i]." ++ fn ++ ";"
          , "            gib_cuda_check(cudaMalloc((void **)&d_soa." ++ fn ++ ", (size_t)n * sizeof(" ++ cty ++ ")), \"cudaMalloc soa " ++ fn ++ "\");"
          , "            gib_cuda_check(cudaMemcpy(d_soa." ++ fn ++ ", h_" ++ fn ++ ", (size_t)n * sizeof(" ++ cty ++ "), cudaMemcpyHostToDevice), \"cudaMemcpy soa " ++ fn ++ "\");"
          , "            free(h_" ++ fn ++ ");"
          , "        }"
          ]) aosFields
        ++ [ "        res.d_soa = d_soa;"
           , "        size_t per_node = " ++ show soaBytesPerNode ++ "ULL;"
           , "        size_t max_smem = gib_cuda_smem_is_enabled() ? ((GIB_CUDA_SMEM_BYTES - 256ULL) / per_node) : 0ULL;"
           , "        res.smem_nodes = (int32_t)((size_t)n < max_smem ? (size_t)n : max_smem);"
           , "        total_bytes = (size_t)n * per_node;"
           ]

      emitConverter = unlines $
        [ "struct GibGpuCacheEntry_" ++ tc ++ " {"
        , "    GibCursor root;"
        , "    GibGpuLayoutMode req_mode;"
        , "    " ++ treeStruct ++ " tree;"
        , "};"
        , "static GibGpuCacheEntry_" ++ tc ++ " gib_gpu_cache_" ++ tc ++ "[64];"
        , "static int gib_gpu_cache_len_" ++ tc ++ " = 0;"
        , ""
        , "static " ++ treeStruct ++ " " ++ convFn ++ "(GibCursor root, GibGpuLayoutMode req_mode) {"
        , "    gib_cuda_init_once();"
        , "    for (int i = 0; i < gib_gpu_cache_len_" ++ tc ++ "; i++) {"
        , "        if (gib_gpu_cache_" ++ tc ++ "[i].root == root && gib_gpu_cache_" ++ tc ++ "[i].req_mode == req_mode) {"
        , "            return gib_gpu_cache_" ++ tc ++ "[i].tree;"
        , "        }"
        , "    }"
        , "    double t0 = gib_gpu_now_ms();"
        , "    " ++ rawStruct ++ " raw = { NULL, NULL, 0, 0 };"
        , "    int32_t root_id = -1;"
        , "    " ++ parseFn ++ "(root, &raw, &root_id);"
        , "    int32_t n = raw.count;"
        , "    double t1 = gib_gpu_now_ms();"
        , ""
        , "    " ++ treeStruct ++ " res; memset(&res, 0, sizeof(res));"
        , "    res.max_depth = gib_compute_max_depth(n, " ++ show arity ++ ", raw.children);"
        , "    GibGpuLayoutMode actual = req_mode;"
        , "    size_t total_bytes = 0;"
        , ""
        , "    int32_t eytz_len = 0;"
        , "    int32_t *eytz_n2o = NULL;"
        , "    if (actual == GIB_LAYOUT_EYTZINGER) {"
        , "        if (!gib_try_build_order_eytzinger(n, " ++ show arity ++ ", raw.children, &eytz_len, &eytz_n2o)) {"
        , "            actual = GIB_LAYOUT_BFS_AOS;"
        , "        }"
        , "    }"
        , "    res.actual_mode = actual;"
        , ""
        , "    if (actual == GIB_LAYOUT_EYTZINGER) {"
        , "        " ++ eytzStruct ++ " *h_eytz = (" ++ eytzStruct ++ " *)calloc((size_t)eytz_len, sizeof(" ++ eytzStruct ++ "));"
        , "        for (int32_t i = 0; i < eytz_len; i++) {"
        , "            int32_t old_id = eytz_n2o[i];"
        , "            if (old_id < 0) { h_eytz[i].tag = 255; continue; }"
        , "            " ++ eytzStruct ++ " en; memset(&en, 0, sizeof(en));"
        , copyEytzScalars
        , "            h_eytz[i] = en;"
        , "        }"
        , "        " ++ eytzStruct ++ " *d_eytz = NULL;"
        , "        total_bytes = (size_t)eytz_len * sizeof(" ++ eytzStruct ++ ");"
        , "        gib_cuda_check(cudaMalloc((void **)&d_eytz, total_bytes), \"cudaMalloc eytz\");"
        , "        gib_cuda_check(cudaMemcpy(d_eytz, h_eytz, total_bytes, cudaMemcpyHostToDevice), \"cudaMemcpy eytz\");"
        , "        free(h_eytz);"
        , "        free(eytz_n2o);"
        , "        res.n_nodes = eytz_len;"
        , "        res.d_eytz = d_eytz;"
        , "        size_t max_smem = gib_cuda_smem_is_enabled() ? (GIB_CUDA_SMEM_BYTES / sizeof(" ++ eytzStruct ++ ")) : 0ULL;"
        , "        res.smem_nodes = (int32_t)((size_t)eytz_len < max_smem ? (size_t)eytz_len : max_smem);"
        , "    } else {"
        , "        int32_t *old_to_new = (int32_t *)malloc((size_t)n * sizeof(int32_t));"
        , "        int32_t *new_to_old = (int32_t *)malloc((size_t)n * sizeof(int32_t));"
        , "        if (actual == GIB_LAYOUT_DFS_AOS) {"
        , "            gib_build_order_dfs(n, old_to_new, new_to_old);"
        , "        } else if (actual == GIB_LAYOUT_VEB) {"
        , "            gib_build_order_veb(n, " ++ show arity ++ ", raw.children, old_to_new, new_to_old);"
        , "        } else {"
        , "            gib_build_order_bfs(n, " ++ show arity ++ ", raw.children, old_to_new, new_to_old);"
        , "        }"
        , "        " ++ flatStruct ++ " *h_aos = (" ++ flatStruct ++ " *)malloc((size_t)n * sizeof(" ++ flatStruct ++ "));"
        , "        for (int32_t i = 0; i < n; i++) {"
        , "            int32_t old_id = new_to_old[i];"
        , "            " ++ flatStruct ++ " nd = raw.nodes[old_id];"
        ]
        ++ [ "            { int32_t oc = raw.children[old_id * " ++ show arity ++ " + " ++ show k ++ "]; nd.c" ++ show k ++ " = (oc >= 0) ? old_to_new[oc] : -1; }"
           | k <- [0 .. arity - 1] ] ++
        [ "            h_aos[i] = nd;"
        , "        }"
        , "        res.n_nodes = n;"
        , "        if (actual == GIB_LAYOUT_BFS_SOA) {"
        , buildSoA
        , "        } else {"
        , "            " ++ flatStruct ++ " *d_aos = NULL;"
        , "            total_bytes = (size_t)n * sizeof(" ++ flatStruct ++ ");"
        , "            gib_cuda_check(cudaMalloc((void **)&d_aos, total_bytes), \"cudaMalloc aos\");"
        , "            gib_cuda_check(cudaMemcpy(d_aos, h_aos, total_bytes, cudaMemcpyHostToDevice), \"cudaMemcpy aos\");"
        , "            res.d_aos = d_aos;"
        , "            size_t max_smem = gib_cuda_smem_is_enabled() ? (GIB_CUDA_SMEM_BYTES / sizeof(" ++ flatStruct ++ ")) : 0ULL;"
        , "            res.smem_nodes = (int32_t)((size_t)n < max_smem ? (size_t)n : max_smem);"
        , "        }"
        , "        free(h_aos);"
        , "        free(old_to_new);"
        , "        free(new_to_old);"
        , "    }"
        , ""
        , "    free(raw.nodes);"
        , "    free(raw.children);"
        , "    double t2 = gib_gpu_now_ms();"
        , "    if (gib_cuda_stats_is_enabled()) {"
        , "        fprintf(stderr, \"[gibbon-cuda-layout] " ++ tc ++ " layout=%s nodes=%d bytes=%zu smem_nodes=%d parse_ms=%.3f build_h2d_ms=%.3f total_conv_ms=%.3f\\n\","
        , "                gib_layout_mode_name(res.actual_mode), res.n_nodes, total_bytes, res.smem_nodes, t1 - t0, t2 - t1, t2 - t0);"
        , "    }"
        , "    if (gib_gpu_cache_len_" ++ tc ++ " < 64) {"
        , "        gib_gpu_cache_" ++ tc ++ "[gib_gpu_cache_len_" ++ tc ++ "++] = { root, req_mode, res };"
        , "    }"
        , "    return res;"
        , "}"
        ]
  in unlines [ emitStructDecl flatStruct aosFields
             , emitStructDecl eytzStruct eytzFields
             , emitSoADecl
             , emitTreeDecl
             , emitRawDecl
             , emitParser
             , emitConverter
             ]

--------------------------------------------------------------------------------
-- * Flat Indexed GPU Tree Traversal Detection & Lowering

data FlatRecKind
  = FlatTailRec
  | FlatBranchBound
      { fbbAccParam :: (Var, Ty)  -- ^ Accumulator parameter (e.g. best :: Float)
      , fbbCmpPrim  :: Prim       -- ^ Pruning comparison operator (<, <=, >, >=)
      }
  | FlatGeneralRec
  deriving (Show, Eq)

data FlatAltInfo = FlatAltInfo
  { faiTag        :: GL.Tag
  , faiScalarBinds :: [(Var, GpuScalarKind, String)] -- ^ (var, kind, slotName)
  , faiChildMap   :: M.Map Var Int                   -- ^ packed child cursor var -> child index 0,1,...
  , faiBody       :: Tail                            -- ^ remaining body after packed unpack
  } deriving (Show, Eq)

data FlatTreeFn = FlatTreeFn
  { ftfName       :: Var
  , ftfTyCon      :: GL.TyCon
  , ftfEndParam   :: Var
  , ftfCurParam   :: Var
  , ftfExtraArgs  :: [(Var, Ty)]
  , ftfValRetTy   :: Ty
  , ftfRecKind    :: FlatRecKind
  , ftfAlts       :: [FlatAltInfo]
  } deriving (Show, Eq)

-- | Detect whether a device-safe L4 function is a packed tree traversal over
-- a known GPU tree datatype, and classify its recursion structure.
detectFlatTreeFn :: M.Map GL.TyCon GpuTreeDesc -> S.Set Var -> FunDecl -> Maybe FlatTreeFn
detectFlatTreeFn gpuTrees devFns fn
  | not (S.member (funName fn) devFns) = Nothing
  | "_" `L.isPrefixOf` fromVar (funName fn) = Nothing
  | otherwise = case (funArgs fn, funRetTy fn) of
      ((endP, CursorTy) : (curP, CursorTy) : extraArgs, ProdTy [CursorTy, valRetTy])
        | valRetTy /= CursorTy -> do
        (tagV, cur1, alts) <- matchTopReadTagSwitch curP (funBody fn)
        let realAlts = [ (t, tl) | (t, tl) <- alts
                       , t /= GL.indirectionAlt && t /= GL.redirectionAlt ]
        if null realAlts then Nothing else do
          (tc, gtd) <- findMatchingTyCon gpuTrees realAlts
          altInfos  <- mapM (parseFlatAlt gtd cur1) realAlts
          let _ = tagV
              recKind = classifyFlatRec (funName fn) extraArgs valRetTy altInfos
          Just FlatTreeFn
            { ftfName      = funName fn
            , ftfTyCon     = tc
            , ftfEndParam  = endP
            , ftfCurParam  = curP
            , ftfExtraArgs = extraArgs
            , ftfValRetTy  = valRetTy
            , ftfRecKind   = recKind
            , ftfAlts      = altInfos
            }
      _ -> Nothing

matchTopReadTagSwitch :: Var -> Tail -> Maybe (Var, Var, [(GL.Tag, Tail)])
matchTopReadTagSwitch curP tl = case tl of
  LetPrimCallT [(tagV, TagTyPacked), (cur1, CursorTy)] ReadTag [VarTriv c]
    (Switch _ (VarTriv tv) (TagAlts alts) _)
    | c == curP && tv == tagV -> Just (tagV, cur1, alts)
  _ -> Nothing

findMatchingTyCon :: M.Map GL.TyCon GpuTreeDesc -> [(GL.Tag, Tail)] -> Maybe (GL.TyCon, GpuTreeDesc)
findMatchingTyCon gpuTrees realAlts =
  listToMaybe
    [ (tc, gtd)
    | (tc, gtd) <- M.toList gpuTrees
    , all (\(t, _) -> M.member t (gtdCons gtd)) realAlts
    , all (\(t, tl) -> maybe False (const True) (parseFlatAlt gtd (toVar "_probe") (t, tl))) realAlts
    ]

-- | Strip the leading packed-cursor unpack sequence from a constructor case arm.
parseFlatAlt :: GpuTreeDesc -> Var -> (GL.Tag, Tail) -> Maybe FlatAltInfo
parseFlatAlt gtd startCur (tag, tail0) = do
  cd <- M.lookup tag (gtdCons gtd)
  (curAfterRans, ranKids, tail1) <- peelShortcuts (gcdShortcuts cd) startCur 1 tail0
  (curAfterScs, scBinds, tail2)  <- peelScalars (gcdScalars cd) curAfterRans tail1
  let childMap0 = M.fromList ranKids
      childMap  = if gcdNumPacked cd >= 1
                  then M.insert curAfterScs 0 childMap0
                  else childMap0
      tail3 = stripDeadCursorJumps tail2
  Just (FlatAltInfo tag scBinds childMap tail3)
  where
    peelShortcuts 0 cur _ tl = Just (cur, [], tl)
    peelShortcuts k _cur childIdx tl = case tl of
      LetPrimCallT [(nextCur, CursorTy), (afterCur, CursorTy), (_, _)] ReadTaggedCursor [VarTriv _] bod -> do
        (cur', restKids, bod') <- peelShortcuts (k - 1) afterCur (childIdx + 1) bod
        let bod'' = stripOneDeadCurAdd bod'
        Just (cur', (nextCur, childIdx) : restKids, bod'')
      _ -> Nothing

    stripOneDeadCurAdd (LetPrimCallT [(_, CursorTy)] AddP [_, _] b) = b
    stripOneDeadCurAdd t = t

    peelScalars [] cur tl = Just (cur, [], tl)
    peelScalars ((sk, slot):rest) _cur tl = case tl of
      LetPrimCallT [(valV, _), (nextCur, CursorTy)] (ReadScalar s) [VarTriv _] bod
        | scalarToKind s == sk -> do
            (cur', restBinds, bod') <- peelScalars rest nextCur bod
            Just (cur', (valV, sk, slot) : restBinds, bod')
      _ -> Nothing

    stripDeadCursorJumps tl = case tl of
      LetPrimCallT [(_, CursorTy)] AddP [_, IntTriv _] bod -> stripDeadCursorJumps bod
      _ -> tl

classifyFlatRec :: Var -> [(Var, Ty)] -> Ty -> [FlatAltInfo] -> FlatRecKind
classifyFlatRec fn extraArgs valRetTy alts
  | all (isTailRecAlt fn) alts = FlatTailRec
  | not (null extraArgs)
  , let accP@(_, accTy) = last extraArgs
  , accTy == valRetTy
  , Just cmpLists <- mapM (branchBoundAltCmps fn (init extraArgs) accP) alts
  , cmpP : _ <- concat cmpLists
  , all (== cmpP) (concat cmpLists) = FlatBranchBound accP cmpP
  | otherwise = FlatGeneralRec

isTailRecAlt :: Var -> FlatAltInfo -> Bool
isTailRecAlt fn alt = go (faiBody alt)
  where
    childSet = M.keysSet (faiChildMap alt)
    go tl = case tl of
      RetValsT [_, _] -> True
      LetCallT False [(e', CursorTy), (v', _)] rator (_ : VarTriv c : _) (RetValsT [VarTriv re, VarTriv rv])
        | rator == fn && S.member c childSet && re == e' && rv == v' -> True
      LetCallT _ _ rator _ bod -> rator /= fn && go bod
      LetPrimCallT _ _ _ bod -> go bod
      LetTrivT _ bod -> go bod
      LetIfT _ (_, a, b) bod -> noSelfCall fn a && noSelfCall fn b && go bod
      IfT _ a b -> go a && go b
      Switch _ _ (TagAlts xs) mb -> all (go . snd) xs && maybe True go mb
      Switch _ _ (IntAlts xs) mb -> all (go . snd) xs && maybe True go mb
      ErrT _ -> True
      _ -> False

noSelfCall :: Var -> Tail -> Bool
noSelfCall fn = go
  where
    go tl = case tl of
      LetCallT _ _ r _ b -> r /= fn && go b
      LetPrimCallT _ _ _ b -> go b
      LetTrivT _ b -> go b
      LetIfT _ (_, a, b) c -> go a && go b && go c
      IfT _ a b -> go a && go b
      Switch _ _ (TagAlts xs) mb -> all (go . snd) xs && maybe True go mb
      Switch _ _ (IntAlts xs) mb -> all (go . snd) xs && maybe True go mb
      TailCall r _ -> r /= fn
      _ -> True

-- | Check if a constructor alt matches the pruned two-child branch-and-bound
-- pattern (like KDTree nnSearch) and return the comparison prims used.
branchBoundAltCmps :: Var -> [(Var, Ty)] -> (Var, Ty) -> FlatAltInfo -> Maybe [Prim]
branchBoundAltCmps fn fixedArgs _accP alt
  | M.null (faiChildMap alt) = if noSelfCall fn (faiBody alt) then Just [] else Nothing
  | otherwise = checkBody (faiBody alt)
  where
    childSet = M.keysSet (faiChildMap alt)
    fixedTrivs = map (VarTriv . fst) fixedArgs

    checkBody tl = case tl of
      LetCallT _ _ r _ b -> if r /= fn then checkBody b else Nothing
      LetPrimCallT _ _ _ b -> checkBody b
      LetTrivT _ b -> checkBody b
      LetIfT _ (_, a, b) c -> if noSelfCall fn a && noSelfCall fn b then checkBody c else Nothing
      IfT _ arm1 arm2 -> do
        c1 <- bbArmCmp arm1
        c2 <- bbArmCmp arm2
        Just [c1, c2]
      _ -> fmap (:[]) (bbArmCmp tl)

    bbArmCmp tl = bbCmpPrim <$> matchBBArm fn childSet fixedTrivs tl

bbCmpOp :: Prim -> String
bbCmpOp p = case p of
  LtP   -> "<"
  LtEqP -> "<="
  GtP   -> ">"
  GtEqP -> ">="
  _     -> "<"

data BBArmMatch = BBArmMatch
  { bbNearChild :: Var
  , bbFarChild  :: Var
  , bbInitAcc   :: Triv
  , bbCmpPrim   :: Prim
  , bbBoundTriv :: Triv
  }

matchBBArm :: Var -> S.Set Var -> [Triv] -> Tail -> Maybe BBArmMatch
matchBBArm fn childSet fixedTrivs tl = case tl of
  LetCallT False [(e1, CursorTy), (acc2, _)] r1 (_ : VarTriv cNear : args1)
    (LetPrimCallT [(cmpV, BoolTy)] cmpP [boundT, VarTriv cmpRhs]
      (IfT (VarTriv ifV)
        (LetCallT False [(e2, CursorTy), (acc3, _)] r2 (_ : VarTriv cFar : args2)
          (RetValsT [VarTriv re2, VarTriv rv2]))
        (RetValsT [VarTriv re1, VarTriv rv1])))
    | r1 == fn && r2 == fn
    , S.member cNear childSet && S.member cFar childSet
    , length args1 == length fixedTrivs + 1
    , init args1 == fixedTrivs
    , length args2 == length fixedTrivs + 1
    , init args2 == fixedTrivs
    , last args2 == VarTriv acc2
    , cmpRhs == acc2 && ifV == cmpV
    , cmpP `elem` [LtP, LtEqP, GtP, GtEqP]
    , re2 == e2 && rv2 == acc3 && re1 == e1 && rv1 == acc2 ->
        Just (BBArmMatch cNear cFar (last args1) cmpP boundT)
  _ -> Nothing

--------------------------------------------------------------------------------
-- * Emit Flat Indexed GPU Tree Traversal Functions

-- | Emit `template <int LAYOUT_MODE> static __device__ <RetTy> <fn>_gpu(...)`
-- supporting:
--   LAYOUT_MODE == 0 : AoS (bfs-aos, veb, dfs-aos)
--   LAYOUT_MODE == 1 : SoA (bfs-soa)
--   LAYOUT_MODE == 2 : Eytzinger (implicit 2*idx+1, 2*idx+2)
emitFlatTreeFn :: FEnv -> M.Map GL.TyCon GpuTreeDesc -> M.Map Var FlatTreeFn -> S.Set Var -> FlatTreeFn -> PassM String
emitFlatTreeFn fenv gpuTrees flatFns sortFns ftf = do
  let tc         = ftfTyCon ftf
      gtd        = gpuTrees M.! tc
      flatStruct = "GibFlatNode_" ++ tc
      eytzStruct = "GibEytzNode_" ++ tc
      treeStruct = "GibGpuTree_" ++ tc
      fnGpuName  = cidStr (ftfName ftf) ++ "_gpu"
      extraParams = [ emitTy ty ++ " " ++ cidStr v | (v, ty) <- ftfExtraArgs ftf ]
      paramsStr  = L.intercalate ", " $
        [ "const " ++ treeStruct ++ " &_gib_tree"
        , "const unsigned char *_gib_smem_raw"
        , "int32_t _gib_idx"
        ] ++ extraParams
      retTyStr   = emitTy (ftfValRetTy ftf)
      venv0      = M.fromList (ftfExtraArgs ftf)

      -- Emit SoA shared-memory pointer setup inside device function (MODE == 1)
      sFields    = gpuTreeScalarFields gtd
      childFlds  = [ ("int32_t", "c" ++ show k, 4) | k <- [0 .. gtdMaxArity gtd - 1] ]
      allSoAFlds = sFields ++ childFlds ++ [("uint8_t", "tag", 1)]

      soaSmemPtrs =
        let go [] _ = []
            go ((cty, fn, _):rest) offExpr =
              let ptrLine = "    const " ++ cty ++ " *_s_" ++ fn ++ " = (const " ++ cty ++ " *)(_gib_smem_raw + (" ++ offExpr ++ "));"
                  nextOff = "((" ++ offExpr ++ ") + (((size_t)_gib_smem_n * sizeof(" ++ cty ++ ") + 15ULL) & ~15ULL))"
              in ptrLine : go rest nextOff
        in [ "    int32_t _gib_smem_n = _gib_tree.smem_nodes;" ] ++ go allSoAFlds "0ULL"

      -- Load node into local variables depending on LAYOUT_MODE
      loadNodeLines =
        [ "        " ++ flatStruct ++ " _nd_aos = {};"
        , "        " ++ eytzStruct ++ " _nd_eytz = {};"
        , "        uint8_t _gib_tag;"
        , "        if constexpr (LAYOUT_MODE == 0) {"
        , "            const " ++ flatStruct ++ " *_s_aos = (const " ++ flatStruct ++ " *)_gib_smem_raw;"
        , "            _nd_aos = (_gib_idx < _gib_smem_n) ? _s_aos[_gib_idx] : gib_ldg_struct(&_gib_tree.d_aos[_gib_idx]);"
        , "            _gib_tag = _nd_aos.tag;"
        , "        } else if constexpr (LAYOUT_MODE == 2) {"
        , "            const " ++ eytzStruct ++ " *_s_eytz = (const " ++ eytzStruct ++ " *)_gib_smem_raw;"
        , "            _nd_eytz = (_gib_idx < _gib_smem_n) ? _s_eytz[_gib_idx] : gib_ldg_struct(&_gib_tree.d_eytz[_gib_idx]);"
        , "            _gib_tag = _nd_eytz.tag;"
        , "        } else {"
        , "            _gib_tag = (_gib_idx < _gib_smem_n) ? _s_tag[_gib_idx] : __ldg(&_gib_tree.d_soa.tag[_gib_idx]);"
        , "        }"
        ]

      emitFieldRead (v, sk, slot) =
        let cty = kindCTy sk
        in [ "                " ++ cty ++ " " ++ cidStr v ++ ";"
           , "                if constexpr (LAYOUT_MODE == 0) { " ++ cidStr v ++ " = _nd_aos." ++ slot ++ "; }"
           , "                else if constexpr (LAYOUT_MODE == 2) { " ++ cidStr v ++ " = _nd_eytz." ++ slot ++ "; }"
           , "                else { " ++ cidStr v ++ " = (_gib_idx < _gib_smem_n) ? _s_" ++ slot ++ "[_gib_idx] : __ldg(&_gib_tree.d_soa." ++ slot ++ "[_gib_idx]); }"
           ]

      emitChildExpr childIdx =
        "(LAYOUT_MODE == 2 ? ((_gib_idx << 1) + " ++ show (childIdx + 1) ++ ") : "
        ++ "(LAYOUT_MODE == 0 ? _nd_aos.c" ++ show childIdx
        ++ " : ((_gib_idx < _gib_smem_n) ? _s_c" ++ show childIdx ++ "[_gib_idx] : __ldg(&_gib_tree.d_soa.c" ++ show childIdx ++ "[_gib_idx]))))"

  case ftfRecKind ftf of
    FlatTailRec -> do
      caseBlocks <- concat <$> mapM (\alt -> do
        let scLines = concatMap emitFieldRead (faiScalarBinds alt)
            venv'   = M.fromList [ (v, scalarKindToTy sk) | (v, sk, _) <- faiScalarBinds alt ] `M.union` venv0
        bodyLines <- emitFlatTailRecBody (ftfName ftf) (ftfExtraArgs ftf) (faiChildMap alt) emitChildExpr venv' fenv sortFns (faiBody alt) 16
        pure $ [ "            case " ++ show (faiTag alt) ++ ": {" ] ++ scLines ++ bodyLines ++ [ "                break;", "            }" ]
        ) (ftfAlts ftf)
      pure $ unlines $
        [ "template <int LAYOUT_MODE>"
        , "static __device__ __forceinline__ " ++ retTyStr ++ " " ++ fnGpuName ++ "(" ++ paramsStr ++ ") {"
        ] ++ soaSmemPtrs ++
        [ "    while (true) {"
        ] ++ loadNodeLines ++
        [ "        switch (_gib_tag) {"
        ] ++ caseBlocks ++
        [ "            default: return (" ++ retTyStr ++ ")0;"
        , "        }"
        , "    }"
        , "}"
        ]

    FlatBranchBound (accV, accTy) cmpP -> do
      let fixedArgs = init (ftfExtraArgs ftf)
          fixedTrivs = map (VarTriv . fst) fixedArgs
          cmpOpStr = bbCmpOp cmpP
      caseBlocks <- concat <$> mapM (\alt -> do
        let scLines = concatMap emitFieldRead (faiScalarBinds alt)
            venv'   = M.fromList [ (v, scalarKindToTy sk) | (v, sk, _) <- faiScalarBinds alt ] `M.union` venv0
        bodyLines <- if M.null (faiChildMap alt)
                     then emitFlatBBLeafBody accV cmpOpStr venv' fenv sortFns (faiBody alt) 16
                     else emitFlatBBNodeBody (ftfName ftf) accV (faiChildMap alt) fixedTrivs emitChildExpr venv' fenv sortFns (faiBody alt) 16
        pure $ [ "            case " ++ show (faiTag alt) ++ ": {" ] ++ scLines ++ bodyLines ++ [ "                break;", "            }" ]
        ) (ftfAlts ftf)
      pure $ unlines $
        [ "template <int LAYOUT_MODE>"
        , "static __device__ __forceinline__ " ++ retTyStr ++ " " ++ fnGpuName ++ "(" ++ paramsStr ++ ") {"
        ] ++ soaSmemPtrs ++
        [ "    int32_t _stk_node[64];"
        , "    " ++ emitTy accTy ++ " _stk_bound[64];"
        , "    int _sp = 0;"
        , "    while (true) {"
        ] ++ loadNodeLines ++
        [ "        switch (_gib_tag) {"
        ] ++ caseBlocks ++
        [ "            default: return " ++ cidStr accV ++ ";"
        , "        }"
        , "    }"
        , "}"
        ]

    FlatGeneralRec -> do
      let _ = flatFns
      caseBlocks <- concat <$> mapM (\alt -> do
        let scLines = concatMap emitFieldRead (faiScalarBinds alt)
            venv'   = M.fromList [ (v, scalarKindToTy sk) | (v, sk, _) <- faiScalarBinds alt ] `M.union` venv0
        bodyLines <- emitFlatGeneralBody (ftfName ftf) (faiChildMap alt) emitChildExpr venv' fenv sortFns (faiBody alt) 12
        pure $ [ "        case " ++ show (faiTag alt) ++ ": {" ] ++ scLines ++ bodyLines ++ [ "            break;", "        }" ]
        ) (ftfAlts ftf)
      pure $ unlines $
        [ "template <int LAYOUT_MODE>"
        , "static __device__ " ++ retTyStr ++ " " ++ fnGpuName ++ "(" ++ paramsStr ++ ") {"
        ] ++ soaSmemPtrs ++
        loadNodeLines ++
        [ "    switch (_gib_tag) {"
        ] ++ caseBlocks ++
        [ "        default: return (" ++ retTyStr ++ ")0;"
        , "    }"
        , "}"
        ]

scalarKindToTy :: GpuScalarKind -> Ty
scalarKindToTy sk = case sk of
  GSInt   -> IntTy
  GSFloat -> FloatTy
  GSChar  -> CharTy
  GSSym   -> SymTy
  GSBool  -> BoolTy

emitFlatTailRecBody :: Var -> [(Var, Ty)] -> M.Map Var Int -> (Int -> String) -> VEnv -> FEnv -> S.Set Var -> Tail -> Int -> PassM [String]
emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv fenv sortFns tl n = case tl of
  RetValsT [_, valT] ->
    pure [ ind n ++ "return " ++ emitTriv venv valT ++ ";" ]
  LetCallT False [(e', CursorTy), (v', _)] rator (_ : VarTriv c : callExtras) (RetValsT [VarTriv re, VarTriv rv])
    | rator == fn && re == e' && rv == v'
    , Just cIdx <- M.lookup c childMap -> do
        let changed = [ (i, pV, pTy, argT)
                      | (i, ((pV, pTy), argT)) <- zip [0 :: Int ..] (zip extraArgs callExtras)
                      , argT /= VarTriv pV ]
            tmps    = [ ind n ++ emitTy pTy ++ " _tco_" ++ show i ++ " = " ++ emitTriv venv argT ++ ";"
                      | (i, _, pTy, argT) <- changed ]
            assigns = [ ind n ++ cidStr pV ++ " = _tco_" ++ show i ++ ";"
                      | (i, pV, _, _) <- changed ]
        pure $ [ ind n ++ "{" ]
            ++ tmps ++ assigns
            ++ [ ind n ++ "_gib_idx = " ++ emitChildExpr cIdx ++ ";"
               , ind n ++ "}"
               , ind n ++ "continue;" ]
  LetCallT _ bnds rator rnds bod -> do
    let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
        callExpr = cidStr rator ++ "(" ++ argsStr ++ ")"
        venv' = M.fromList bnds `M.union` venv
    pre <- emitSimpleCallBind bnds rator callExpr fenv n
    bod' <- emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim True venv fenv sortFns bnds prm rnds n
    bod' <- emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetTrivT (v, ty, tr) bod -> do
    let venv' = M.insert v ty venv
    bod' <- emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv' fenv sortFns bod n
    pure ((ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";") : bod')
  LetIfT bnds (tst, conT, elsT) bod -> do
    let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
        venv' = M.fromList bnds `M.union` venv
    cLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns conT bnds) (ProdTy (map snd bnds)) (n + 4)
    eLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns elsT bnds) (ProdTy (map snd bnds)) (n + 4)
    bLines <- emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv' fenv sortFns bod n
    pure $ decls ++ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"] ++ bLines
  IfT tst conT elsT -> do
    cLines <- emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv fenv sortFns conT (n + 4)
    eLines <- emitFlatTailRecBody fn extraArgs childMap emitChildExpr venv fenv sortFns elsT (n + 4)
    pure $ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"]
  ErrT msg -> pure [ind n ++ "/* err: " ++ msg ++ " */ return 0;"]
  _ -> pure [ind n ++ "return 0;"]

emitFlatBBLeafBody :: Var -> String -> VEnv -> FEnv -> S.Set Var -> Tail -> Int -> PassM [String]
emitFlatBBLeafBody accV cmpOpStr venv fenv sortFns tl n = case tl of
  RetValsT [_, valT] ->
    pure [ ind n ++ cidStr accV ++ " = " ++ emitTriv venv valT ++ ";"
         , ind n ++ "bool _found = false;"
         , ind n ++ "while (_sp > 0) {"
         , ind n ++ "    --_sp;"
         , ind n ++ "    if (_stk_bound[_sp] " ++ cmpOpStr ++ " " ++ cidStr accV ++ ") {"
         , ind n ++ "        _gib_idx = _stk_node[_sp];"
         , ind n ++ "        _found = true;"
         , ind n ++ "        break;"
         , ind n ++ "    }"
         , ind n ++ "}"
         , ind n ++ "if (!_found) return " ++ cidStr accV ++ ";"
         , ind n ++ "continue;"
         ]
  LetCallT _ bnds rator rnds bod -> do
    let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
        callExpr = cidStr rator ++ "(" ++ argsStr ++ ")"
        venv' = M.fromList bnds `M.union` venv
    pre <- emitSimpleCallBind bnds rator callExpr fenv n
    bod' <- emitFlatBBLeafBody accV cmpOpStr venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim True venv fenv sortFns bnds prm rnds n
    bod' <- emitFlatBBLeafBody accV cmpOpStr venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetTrivT (v, ty, tr) bod -> do
    let venv' = M.insert v ty venv
    bod' <- emitFlatBBLeafBody accV cmpOpStr venv' fenv sortFns bod n
    pure ((ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";") : bod')
  LetIfT bnds (tst, conT, elsT) bod -> do
    let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
        venv' = M.fromList bnds `M.union` venv
    cLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns conT bnds) (ProdTy (map snd bnds)) (n + 4)
    eLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns elsT bnds) (ProdTy (map snd bnds)) (n + 4)
    bLines <- emitFlatBBLeafBody accV cmpOpStr venv' fenv sortFns bod n
    pure $ decls ++ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"] ++ bLines
  IfT tst conT elsT -> do
    cLines <- emitFlatBBLeafBody accV cmpOpStr venv fenv sortFns conT (n + 4)
    eLines <- emitFlatBBLeafBody accV cmpOpStr venv fenv sortFns elsT (n + 4)
    pure $ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"]
  _ -> pure [ind n ++ "return " ++ cidStr accV ++ ";"]

emitFlatBBNodeBody :: Var -> Var -> M.Map Var Int -> [Triv] -> (Int -> String) -> VEnv -> FEnv -> S.Set Var -> Tail -> Int -> PassM [String]
emitFlatBBNodeBody fn accV childMap fixedTrivs emitChildExpr venv fenv sortFns tl n =
  let childSet = M.keysSet childMap
      emitArm BBArmMatch{bbNearChild, bbFarChild, bbInitAcc, bbBoundTriv} k =
        let nearIdx = childMap M.! bbNearChild
            farIdx  = childMap M.! bbFarChild
        in [ ind k ++ cidStr accV ++ " = " ++ emitTriv venv bbInitAcc ++ ";"
           , ind k ++ "int32_t _near_idx = " ++ emitChildExpr nearIdx ++ ";"
           , ind k ++ "int32_t _far_idx = " ++ emitChildExpr farIdx ++ ";"
           , ind k ++ "if (_sp < 64) {"
           , ind k ++ "    _stk_node[_sp] = _far_idx;"
           , ind k ++ "    _stk_bound[_sp] = " ++ emitTriv venv bbBoundTriv ++ ";"
           , ind k ++ "    _sp++;"
           , ind k ++ "}"
           , ind k ++ "_gib_idx = _near_idx;"
           , ind k ++ "continue;"
           ]
  in case tl of
    LetCallT _ bnds rator rnds bod -> do
      let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
          callExpr = cidStr rator ++ "(" ++ argsStr ++ ")"
          venv' = M.fromList bnds `M.union` venv
      pre <- emitSimpleCallBind bnds rator callExpr fenv n
      bod' <- emitFlatBBNodeBody fn accV childMap fixedTrivs emitChildExpr venv' fenv sortFns bod n
      pure (pre ++ bod')
    LetPrimCallT bnds prm rnds bod -> do
      let venv' = M.fromList bnds `M.union` venv
      pre  <- emitPrim True venv fenv sortFns bnds prm rnds n
      bod' <- emitFlatBBNodeBody fn accV childMap fixedTrivs emitChildExpr venv' fenv sortFns bod n
      pure (pre ++ bod')
    LetTrivT (v, ty, tr) bod -> do
      let venv' = M.insert v ty venv
      bod' <- emitFlatBBNodeBody fn accV childMap fixedTrivs emitChildExpr venv' fenv sortFns bod n
      pure ((ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";") : bod')
    LetIfT bnds (tst, conT, elsT) bod -> do
      let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
          venv' = M.fromList bnds `M.union` venv
      cLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns conT bnds) (ProdTy (map snd bnds)) (n + 4)
      eLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns elsT bnds) (ProdTy (map snd bnds)) (n + 4)
      bLines <- emitFlatBBNodeBody fn accV childMap fixedTrivs emitChildExpr venv' fenv sortFns bod n
      pure $ decls ++ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"] ++ bLines
    IfT tst arm1 arm2
      | Just m1 <- matchBBArm fn childSet fixedTrivs arm1
      , Just m2 <- matchBBArm fn childSet fixedTrivs arm2 ->
          pure $ [ ind n ++ "if (" ++ emitTriv venv tst ++ ") {" ]
                 ++ emitArm m1 (n + 4)
                 ++ [ ind n ++ "} else {" ]
                 ++ emitArm m2 (n + 4)
                 ++ [ ind n ++ "}" ]
    _ | Just m <- matchBBArm fn childSet fixedTrivs tl ->
          pure (emitArm m n)
    _ -> pure [ ind n ++ "return " ++ cidStr accV ++ ";" ]

emitFlatGeneralBody :: Var -> M.Map Var Int -> (Int -> String) -> VEnv -> FEnv -> S.Set Var -> Tail -> Int -> PassM [String]
emitFlatGeneralBody fn childMap emitChildExpr venv fenv sortFns tl n = case tl of
  RetValsT [_, valT] ->
    pure [ ind n ++ "return " ++ emitTriv venv valT ++ ";" ]
  LetCallT _ [(e', CursorTy), (v', vTy)] rator (_ : VarTriv c : rest) bod
    | rator == fn
    , Just cIdx <- M.lookup c childMap -> do
        let argsStr = L.intercalate ", " $
              [ "_gib_tree", "_gib_smem_raw", emitChildExpr cIdx ] ++ map (emitTriv venv) rest
            pre = [ ind n ++ "GibCursor " ++ cidStr e' ++ " = NULL;"
                  , ind n ++ emitTy vTy ++ " " ++ cidStr v' ++ " = " ++ cidStr fn ++ "_gpu<LAYOUT_MODE>(" ++ argsStr ++ ");" ]
            venv' = M.fromList [(e', CursorTy), (v', vTy)] `M.union` venv
        bod' <- emitFlatGeneralBody fn childMap emitChildExpr venv' fenv sortFns bod n
        pure (pre ++ bod')
  LetCallT _ bnds rator rnds bod -> do
    let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
        callExpr = cidStr rator ++ "(" ++ argsStr ++ ")"
        venv' = M.fromList bnds `M.union` venv
    pre <- emitSimpleCallBind bnds rator callExpr fenv n
    bod' <- emitFlatGeneralBody fn childMap emitChildExpr venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim True venv fenv sortFns bnds prm rnds n
    bod' <- emitFlatGeneralBody fn childMap emitChildExpr venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetTrivT (v, ty, tr) bod -> do
    let venv' = M.insert v ty venv
    bod' <- emitFlatGeneralBody fn childMap emitChildExpr venv' fenv sortFns bod n
    pure ((ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";") : bod')
  LetIfT bnds (tst, conT, elsT) bod -> do
    let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
        venv' = M.fromList bnds `M.union` venv
    cLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns conT bnds) (ProdTy (map snd bnds)) (n + 4)
    eLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns elsT bnds) (ProdTy (map snd bnds)) (n + 4)
    bLines <- emitFlatGeneralBody fn childMap emitChildExpr venv' fenv sortFns bod n
    pure $ decls ++ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"] ++ bLines
  IfT tst conT elsT -> do
    cLines <- emitFlatGeneralBody fn childMap emitChildExpr venv fenv sortFns conT (n + 4)
    eLines <- emitFlatGeneralBody fn childMap emitChildExpr venv fenv sortFns elsT (n + 4)
    pure $ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"]
  _ -> pure [ ind n ++ "return 0;" ]

emitSimpleCallBind :: [(Var, Ty)] -> Var -> String -> FEnv -> Int -> PassM [String]
emitSimpleCallBind bnds ratr callExpr fenv n = case bnds of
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

--------------------------------------------------------------------------------
-- * Device-safety analysis (fixed point over call graph)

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
  ReadScalar{}    -> True
  ReadCursor      -> True
  ReadTaggedCursor -> True
  SizeOfPacked    -> True
  SizeOfScalar    -> True
  VNthP{}         -> True
  VLengthP{}      -> True
  InplaceVUpdateP{} -> True
  _               -> False

isDeviceSafeTy :: Ty -> Bool
isDeviceSafeTy ty = case ty of
  IntTy          -> True
  CharTy         -> True
  FloatTy        -> True
  BoolTy         -> True
  TagTyPacked    -> True
  TagTyBoxed     -> True
  SymTy          -> True
  CursorTy       -> True
  PtrTy          -> True
  ProdTy ts      -> all isDeviceSafeTy ts
  VectorTy t     -> isDeviceSafeTy t
  _              -> False

tailDeviceCheck :: Tail -> (Bool, S.Set Var)
tailDeviceCheck = go
  where
    go tl = case tl of
      EndOfMain -> (False, S.empty)
      RetValsT _ -> (True, S.empty)
      AssnValsT _ mb -> maybe (True, S.empty) go mb
      LetCallT False _ rator _ bod ->
        let (ok, cs) = go bod in (ok, S.insert rator cs)
      LetCallT True _ _ _ _ -> (False, S.empty)
      LetPrimCallT _ prm _ bod ->
        if isDeviceSafePrim prm then go bod else (False, S.empty)
      LetTrivT _ bod -> go bod
      LetIfT _ (_, a, b) bod -> combine3 (go a) (go b) (go bod)
      LetUnpackT _ _ bod -> go bod
      LetAllocT{} -> (False, S.empty)
      LetAvailT _ bod -> go bod
      IfT _ a b -> combine2 (go a) (go b)
      ErrT _ -> (True, S.empty)
      LetTimedT{} -> (False, S.empty)
      Switch _ _ alts mb ->
        let branches = case alts of
              TagAlts ls -> map snd ls
              IntAlts ls -> map snd ls
            allB = branches ++ maybe [] (:[]) mb
        in foldr (\t acc -> combine2 (go t) acc) (True, S.empty) allB
      TailCall rator _ -> (True, S.singleton rator)
      Goto _ -> (True, S.empty)
      LetArenaT{} -> (False, S.empty)

    combine2 (a, s1) (b, s2) = (a && b, S.union s1 s2)
    combine3 x y z = combine2 x (combine2 y z)

computeDeviceSafeFns :: [FunDecl] -> S.Set Var -> S.Set Var
computeDeviceSafeFns funs sortFns = fixpoint initSafe
  where
    info = M.fromList
      [ ( funName fn
        , ( all (isDeviceSafeTy . snd) (funArgs fn)
            && isDeviceSafeTy (funRetTy fn)
            && not (S.member (funName fn) sortFns)
            && primOk
          , callees
          )
        )
      | fn <- funs
      , let (primOk, callees) = tailDeviceCheck (funBody fn)
      ]
    initSafe = S.fromList [ f | (f, (ok, _)) <- M.toList info, ok ]
    fixpoint s =
      let s' = S.filter (\f -> let (_, cs) = info M.! f in S.isSubsetOf cs s) s
      in if s' == s then s else fixpoint s'

--------------------------------------------------------------------------------
-- * Data-parallel vector-fill loop detection

data VectorLoopInfo = VectorLoopInfo
  { vliVecParam    :: Var
  , vliIdxParam    :: Var
  , vliEndParam    :: Var
  , vliStepBody    :: Tail
  , vliBaseRet     :: Tail
  , vliTreeArg     :: Maybe (Var, GL.TyCon) -- ^ (tree cursor param, TyCon) if calling a FlatTreeFn
  }

detectVectorLoop :: S.Set Var -> M.Map Var FlatTreeFn -> FunDecl -> Maybe VectorLoopInfo
detectVectorLoop deviceFns flatFns fn
  | not (S.member (funName fn) deviceFns) = Nothing
  | otherwise = do
      let params = funArgs fn
          paramMap = M.fromList params
      (condVar, baseBranch, stepBranch, prims) <- matchLoopHeader (funBody fn)
      (idxV, endV) <- matchIdxEndCond paramMap prims condVar
      (vecV, cleanStep) <- matchStepAndRecurse (funName fn) params idxV prims stepBranch
      if noVecReads vecV cleanStep
        then do
          let treeArg = findTreeArgInStep flatFns (M.keysSet paramMap) cleanStep
          Just VectorLoopInfo
            { vliVecParam = vecV
            , vliIdxParam = idxV
            , vliEndParam = endV
            , vliStepBody = cleanStep
            , vliBaseRet  = baseBranch
            , vliTreeArg  = treeArg
            }
        else Nothing
  where
    matchLoopHeader tl = go M.empty tl
      where
        go prims (LetPrimCallT [(v, _)] p args bod) = go (M.insert v (p, args) prims) bod
        go prims (IfT (VarTriv cv) conT elsT)       = Just (cv, conT, elsT, prims)
        go _     _                                  = Nothing

    matchIdxEndCond pmap prims cv = case M.lookup cv prims of
      Just (EqP, [VarTriv a, VarTriv b])
        | M.lookup a pmap == Just IntTy && M.lookup b pmap == Just IntTy -> Just (a, b)
      Just (GtEqP, [VarTriv a, VarTriv b])
        | M.lookup a pmap == Just IntTy && M.lookup b pmap == Just IntTy -> Just (a, b)
      _ -> Nothing

    matchStepAndRecurse selfFn params idxV initPrims stepTl = go initPrims stepTl
      where
        paramNames = map fst params
        paramMap = M.fromList params

        go prims tl = case tl of
          LetPrimCallT [(v, ty)] p args bod -> do
            case p of
              InplaceVUpdateP _ -> case args of
                [VarTriv uv, VarTriv ix, valT]
                  | ix == idxV
                  , M.lookup uv paramMap /= Nothing
                  , checkRecCall (M.insert v (p, args) prims) uv bod ->
                      Just (uv, LetPrimCallT [(v, ty)] p [VarTriv uv, VarTriv ix, valT] (RetValsT []))
                _ -> Nothing
              _ -> do
                (vecV, bod') <- go (M.insert v (p, args) prims) bod
                Just (vecV, LetPrimCallT [(v, ty)] p args bod')
          LetTrivT bnd bod -> do
            (vecV, bod') <- go prims bod
            Just (vecV, LetTrivT bnd bod')
          LetCallT False bnds rator rands bod -> do
            (vecV, bod') <- go prims bod
            Just (vecV, LetCallT False bnds rator rands bod')
          LetIfT bnds ife bod -> do
            (vecV, bod') <- go prims bod
            Just (vecV, LetIfT bnds ife bod')
          _ -> Nothing

        checkRecCall prims vecV (LetPrimCallT [(v, _)] p args bod) =
          checkRecCall (M.insert v (p, args) prims) vecV bod
        checkRecCall prims vecV (LetTrivT _ bod) =
          checkRecCall prims vecV bod
        checkRecCall prims vecV (TailCall rator args)
          | rator == selfFn && length args == length paramNames =
              all (checkArg prims vecV) (zip paramNames args)
        checkRecCall prims vecV (LetCallT False bnds rator args (RetValsT retTrivs))
          | rator == selfFn && length args == length paramNames
          , map (VarTriv . fst) bnds == retTrivs =
              all (checkArg prims vecV) (zip paramNames args)
        checkRecCall _ _ _ = False

        checkArg prims vecV (p, arg)
          | p == vecV = case arg of
              VarTriv v -> v == vecV || isInplaceUpdateOf prims vecV v
              _         -> False
          | p == idxV = isIdxPlusOne prims arg
          | otherwise = arg == VarTriv p

        isInplaceUpdateOf prims vecV v = case M.lookup v prims of
          Just (InplaceVUpdateP _, [VarTriv uv, _, _]) -> uv == vecV
          _ -> False

        isIdxPlusOne prims (VarTriv v) = case M.lookup v prims of
          Just (AddP, [VarTriv a, IntTriv 1]) -> a == idxV
          Just (AddP, [IntTriv 1, VarTriv a]) -> a == idxV
          _                                   -> False
        isIdxPlusOne _ _ = False

findTreeArgInStep :: M.Map Var FlatTreeFn -> S.Set Var -> Tail -> Maybe (Var, GL.TyCon)
findTreeArgInStep flatFns paramSet = go
  where
    go tl = case tl of
      LetCallT _ _ rator (_ : VarTriv c : _) bod
        | Just ftf <- M.lookup rator flatFns
        , S.member c paramSet -> Just (c, ftfTyCon ftf)
        | otherwise -> go bod
      LetPrimCallT _ _ _ b -> go b
      LetTrivT _ b -> go b
      LetIfT _ (_, a, b) c -> go a `orElse` go b `orElse` go c
      IfT _ a b -> go a `orElse` go b
      _ -> Nothing
    orElse (Just x) _ = Just x
    orElse Nothing  y = y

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
      AssnValsT ls mb -> not (any (\(_, _, tr) -> mentionsVec tr) ls) && maybe True go mb
      LetCallT _ _ _ rnds b -> not (any mentionsVec rnds) && go b
      LetPrimCallT _ (InplaceVUpdateP _) [VarTriv uv, idxT, valT] b
        | uv == vecV -> not (mentionsVec idxT) && not (mentionsVec valT) && go b
      LetPrimCallT _ _ rnds b -> not (any mentionsVec rnds) && go b
      LetTrivT (_, _, tr) b -> not (mentionsVec tr) && go b
      LetIfT _ (tst, a, c) b -> not (mentionsVec tst) && go a && go c && go b
      LetUnpackT _ scrt b -> scrt /= vecV && go b
      LetAllocT _ vals b -> not (any (mentionsVec . snd) vals) && go b
      LetAvailT _ b -> go b
      IfT tst a b -> not (mentionsVec tst) && go a && go b
      ErrT _ -> True
      LetTimedT _ _ t b -> go t && go b
      Switch _ tr alts mb -> not (mentionsVec tr) && allAlts alts && maybe True go mb
      TailCall _ rnds -> not (any mentionsVec rnds)
      Goto _ -> True
      LetArenaT _ b -> go b
    allAlts (TagAlts ls) = all (go . snd) ls
    allAlts (IntAlts ls) = all (go . snd) ls

--------------------------------------------------------------------------------
-- * Self-tail-call elimination (for non-tree device helpers like heavyKernel)

hasSelfTailCall :: Var -> Tail -> Bool
hasSelfTailCall fn = go
  where
    go tl = case tl of
      TailCall r _ -> r == fn
      LetCallT False bnds r _ (RetValsT ts)
        | r == fn && map (VarTriv . fst) bnds == ts -> True
      LetCallT _ _ _ _ b -> go b
      LetPrimCallT _ _ _ b -> go b
      LetTrivT _ b -> go b
      LetIfT _ (_, a, b) c -> go a || go b || go c
      IfT _ a b -> go a || go b
      Switch _ _ (TagAlts xs) mb -> any (go . snd) xs || maybe False go mb
      Switch _ _ (IntAlts xs) mb -> any (go . snd) xs || maybe False go mb
      _ -> False

emitTcoJump :: VEnv -> [(Var, Ty)] -> [Triv] -> Int -> [String]
emitTcoJump venv params rnds n =
  let tmps = [ (p, ty, tr, "_tco_" ++ show i) | ((p, ty), tr, i) <- zip3 params rnds [0 :: Int ..] ]
      decls = [ ind n ++ emitTy ty ++ " " ++ tmp ++ " = " ++ emitTriv venv tr ++ ";"
              | (_, ty, tr, tmp) <- tmps ]
      assigns = [ ind n ++ cidStr p ++ " = " ++ tmp ++ ";" | (p, _, _, tmp) <- tmps ]
  in [ ind n ++ "{" ] ++ decls ++ assigns ++ [ ind n ++ "goto __gib_tco_loop;", ind n ++ "}" ]

--------------------------------------------------------------------------------
-- * Sort-function collection

collectSortFns :: Prog -> S.Set Var
collectSortFns (Prog _ _ funs mtal) = foldl go S.empty allTails
  where
    allTails = (case mtal of Just (PrintExp t) -> [t]; Nothing -> []) ++ map funBody funs
    go acc tl = case tl of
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
      LetTimedT{timed, bod} -> go (go acc timed) bod
      Switch _ _ alts mb ->
        let acc1 = maybe acc (go acc) mb
            ls = case alts of TagAlts xs -> map snd xs; IntAlts xs -> map snd xs
        in foldr (\b a -> go a b) acc1 ls
      LetArenaT{bod} -> go acc bod
      _ -> acc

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
  in unlines $ ["typedef enum {"] ++ map (\d -> "    " ++ d ++ ",") decls ++ ["} GibDatatype;"]

emitInitInfoTable :: InfoTable -> String
emitInitInfoTable info_tbl =
  let totalTys = length builtinFieldTys + M.size info_tbl
      maxFlds  = maximum (1 : [ length (field_tys dci) | dcMap <- M.elems info_tbl, dci <- M.elems dcMap ])
      inserts  = concatMap emitTyCon (M.toList info_tbl)
  in unlines $
    [ "static void info_table_initialize(void) {"
    , "    int error = gib_info_table_initialize(" ++ show totalTys ++ ");"
    , "    if (error < 0) { fprintf(stderr, \"Couldn't initialize info table\\n\"); exit(1); }"
    , "    uint32_t field_tys[" ++ show maxFlds ++ "];"
    ] ++ inserts ++
    [ "    gib_info_table_finalize();"
    , "}"
    ]
  where
    emitTyCon (tc, dcMap) = concatMap (emitDCon tc) (M.elems dcMap)
    emitDCon tc DataConInfo{dcon_tag, scalar_bytes, num_shortcut, num_scalars, num_packed, field_tys} =
      let packedTys = [ pt ++ "_T" | L3.PackedTy pt _ <- field_tys ]
          assigns = [ "    field_tys[" ++ show i ++ "] = " ++ pt ++ ";" | (pt, i) <- zip packedTys [0 :: Int ..] ]
      in assigns ++
         [ "    error = gib_info_table_insert_packed_dcon(" ++ tc ++ "_T, " ++ show dcon_tag
           ++ ", " ++ show scalar_bytes ++ ", " ++ show num_shortcut
           ++ ", " ++ show num_scalars ++ ", " ++ show num_packed
           ++ ", field_tys, " ++ show (length packedTys) ++ ");"
         , "    if (error < 0) { fprintf(stderr, \"Info table insert failed\\n\"); exit(1); }"
         ]

emitInitSymTable :: SymTable -> String
emitInitSymTable sym_tbl = unlines $
  [ "static void symbol_table_initialize(void) {" ]
  ++ [ "    gib_add_symbol(" ++ show k ++ ", (char *)" ++ show v ++ ");" | (k, v) <- M.toList sym_tbl ]
  ++ [ "}" ]

--------------------------------------------------------------------------------
-- * Function Prototypes & Definitions

type VEnv = M.Map Var Ty
type FEnv = M.Map Var ([Ty], Ty)

emitFunProto :: S.Set Var -> S.Set Var -> M.Map Var VectorLoopInfo -> FunDecl -> [String]
emitFunProto devFns sortFns vecLoops FunDecl{funName, funArgs, funRetTy} =
  let isDev = S.member funName devFns && not (M.member funName vecLoops)
      qual  = if isDev then "__host__ __device__ " else ""
      argsS = if S.member funName sortFns
              then L.intercalate ", " [ "const void *" ++ cidStr v | (v, _) <- funArgs ]
              else L.intercalate ", " [ emitTy t ++ " " ++ cidStr v | (v, t) <- funArgs ]
  in [ qual ++ emitTy funRetTy ++ " " ++ cidStr funName ++ "(" ++ argsS ++ ");" ]

emitFunDef :: FEnv -> S.Set Var -> M.Map GL.TyCon GpuTreeDesc -> M.Map Var FlatTreeFn -> S.Set Var -> M.Map Var VectorLoopInfo -> FunDecl -> PassM String
emitFunDef fenv devFns gpuTrees flatFns sortFns vecLoops fn@FunDecl{funName, funArgs, funRetTy, funBody} =
  case M.lookup funName vecLoops of
    Just vli -> emitVectorLoopKernelAndHost fenv gpuTrees flatFns sortFns fn vli
    Nothing  -> do
      let isDev  = S.member funName devFns
          qual   = if isDev then "__host__ __device__ " else ""
          isSort = S.member funName sortFns
          venv   = M.fromList funArgs
          argsS  = if isSort
                   then L.intercalate ", " [ "const void *_sort_arg_" ++ show i | (_, i) <- zip funArgs [0 :: Int ..] ]
                   else L.intercalate ", " [ emitTy t ++ " " ++ cidStr v | (v, t) <- funArgs ]
          sortUnpack = if isSort
                       then [ "    " ++ emitTy t ++ " " ++ cidStr v ++ " = *(const " ++ emitTy t ++ " *)_sort_arg_" ++ show i ++ ";"
                            | ((v, t), i) <- zip funArgs [0 :: Int ..] ]
                       else []
          useTco = isDev && not isSort && hasSelfTailCall funName funBody
          tcoCtx = if useTco then Just (funName, funArgs) else Nothing
          tcoLbl = if useTco then ["__gib_tco_loop: ;"] else []
      bodyLines <- emitTail isDev False tcoCtx venv fenv sortFns funBody funRetTy 4
      pure $ unlines $
        [ qual ++ emitTy funRetTy ++ " " ++ cidStr funName ++ "(" ++ argsS ++ ") {" ]
        ++ sortUnpack ++ tcoLbl ++ bodyLines ++
        [ "}" ]

emitVectorLoopKernelAndHost :: FEnv -> M.Map GL.TyCon GpuTreeDesc -> M.Map Var FlatTreeFn -> S.Set Var -> FunDecl -> VectorLoopInfo -> PassM String
emitVectorLoopKernelAndHost fenv gpuTrees flatFns sortFns FunDecl{funName, funArgs, funRetTy} vli = do
  let idxV  = vliIdxParam vli
      endV  = vliEndParam vli
      venv  = M.fromList funArgs
      argsS = L.intercalate ", " [ emitTy t ++ " " ++ cidStr v | (v, t) <- funArgs ]
      otherVecs = [ v | (v, VectorTy _) <- funArgs, v /= vliVecParam vli ]
      noAliasCond = case otherVecs of
        [] -> ""
        vs -> " && " ++ L.intercalate " && "
                [ "!gib_cuda_vecs_overlap(" ++ cidStr (vliVecParam vli) ++ ", " ++ cidStr ov ++ ")" | ov <- vs ]
      hostFallbackStepLines = emitTail False True Nothing venv fenv sortFns (vliStepBody vli) funRetTy 8
      hostBaseLines         = emitTail False False Nothing venv fenv sortFns (vliBaseRet vli) funRetTy 4
  fbStep <- hostFallbackStepLines
  fbBase <- hostBaseLines

  case vliTreeArg vli of
    Just (treeCurV, tc) -> do
      let gtd        = gpuTrees M.! tc
          flatStruct = "GibFlatNode_" ++ tc
          eytzStruct = "GibEytzNode_" ++ tc
          treeStruct = "GibGpuTree_" ++ tc
          convFn     = "gib_convert_" ++ tc ++ "_to_gpu"
          kernName   = cidStr funName ++ "_layout_kernel"
          sFields    = gpuTreeScalarFields gtd
          childFlds  = [ ("int32_t", "c" ++ show k, 4) | k <- [0 .. gtdMaxArity gtd - 1] ]
          allSoAFlds = sFields ++ childFlds ++ [("uint8_t", "tag", 1)]

          kernParams = L.intercalate ", " $
            [ treeStruct ++ " _gib_tree" ]
            ++ [ emitTy t ++ " " ++ cidStr v | (v, t) <- funArgs, v /= treeCurV ]
          kernCallArgs = L.intercalate ", " $
            [ "_gib_gpu_tree" ]
            ++ [ cidStr v | (v, _) <- funArgs, v /= treeCurV ]

          -- Cooperative shared-memory loader inside templated kernel
          soaLoadLines =
            let go [] _ = []
                go ((cty, fn, _):rest) offExpr =
                  let nextOff = "((" ++ offExpr ++ ") + (((size_t)_gib_smem_n * sizeof(" ++ cty ++ ") + 15ULL) & ~15ULL))"
                  in [ "            { " ++ cty ++ " *_s = (" ++ cty ++ " *)(_gib_smem_raw + (" ++ offExpr ++ "));"
                     , "              for (int32_t _i = (int32_t)threadIdx.x; _i < _gib_smem_n; _i += (int32_t)blockDim.x) _s[_i] = _gib_tree.d_soa." ++ fn ++ "[_i]; }"
                     ] ++ go rest nextOff
            in go allSoAFlds "0ULL"

          -- Compute SoA smem bytes on host
          soaSmemBytesExpr =
            let go [] acc = acc
                go ((cty, _, _):rest) acc =
                  go rest ("(" ++ acc ++ " + (((size_t)_gib_gpu_tree.smem_nodes * sizeof(" ++ cty ++ ") + 15ULL) & ~15ULL))")
            in go allSoAFlds "0ULL"

      kernStepLines <- emitKernelStepWithFlatTree flatFns treeCurV venv fenv sortFns (vliStepBody vli) 8

      pure $ unlines $
        [ "template <int LAYOUT_MODE>"
        , "__global__ void __launch_bounds__(256) " ++ kernName ++ "(" ++ kernParams ++ ") {"
        , "    extern __shared__ unsigned char _gib_smem_raw[];"
        , "    int32_t _gib_smem_n = _gib_tree.smem_nodes;"
        , "    if (_gib_smem_n > 0) {"
        , "        if constexpr (LAYOUT_MODE == 0) {"
        , "            " ++ flatStruct ++ " *_s_aos = (" ++ flatStruct ++ " *)_gib_smem_raw;"
        , "            for (int32_t _i = (int32_t)threadIdx.x; _i < _gib_smem_n; _i += (int32_t)blockDim.x) {"
        , "                _s_aos[_i] = _gib_tree.d_aos[_i];"
        , "            }"
        , "        } else if constexpr (LAYOUT_MODE == 2) {"
        , "            " ++ eytzStruct ++ " *_s_eytz = (" ++ eytzStruct ++ " *)_gib_smem_raw;"
        , "            for (int32_t _i = (int32_t)threadIdx.x; _i < _gib_smem_n; _i += (int32_t)blockDim.x) {"
        , "                _s_eytz[_i] = _gib_tree.d_eytz[_i];"
        , "            }"
        , "        } else {"
        ] ++ soaLoadLines ++
        [ "        }"
        , "        __syncthreads();"
        , "    }"
        , "    GibInt _gib_gid = (GibInt)blockIdx.x * (GibInt)blockDim.x + (GibInt)threadIdx.x;"
        , "    " ++ cidStr idxV ++ " += _gib_gid;"
        , "    if (" ++ cidStr idxV ++ " < " ++ cidStr endV ++ ") {"
        ] ++ kernStepLines ++
        [ "    }"
        , "}"
        , ""
        , emitTy funRetTy ++ " " ++ cidStr funName ++ "(" ++ argsS ++ ") {"
        , "    GibInt _gib_n = " ++ cidStr endV ++ " - " ++ cidStr idxV ++ ";"
        , "    if (_gib_n >= gib_cuda_threshold()" ++ noAliasCond ++ ") {"
        , "        GibGpuLayoutMode _req_mode = gib_cuda_get_layout_mode();"
        , "        " ++ treeStruct ++ " _gib_gpu_tree = " ++ convFn ++ "(" ++ cidStr treeCurV ++ ", _req_mode);"
        , "        if (_gib_gpu_tree.max_depth < 64) {"
        , "        gib_cuda_prefetch_all();"
        , "        int _bs = gib_cuda_block_size();"
        , "        int _gs = (int)((_gib_n + _bs - 1) / _bs);"
        , "        if (_gib_gpu_tree.actual_mode == GIB_LAYOUT_EYTZINGER) {"
        , "            size_t _smem = (size_t)_gib_gpu_tree.smem_nodes * sizeof(" ++ eytzStruct ++ ");"
        , "            " ++ kernName ++ "<2><<<_gs, _bs, _smem>>>(" ++ kernCallArgs ++ ");"
        , "        } else if (_gib_gpu_tree.actual_mode == GIB_LAYOUT_BFS_SOA) {"
        , "            size_t _smem = " ++ soaSmemBytesExpr ++ ";"
        , "            " ++ kernName ++ "<1><<<_gs, _bs, _smem>>>(" ++ kernCallArgs ++ ");"
        , "        } else {"
        , "            size_t _smem = (size_t)_gib_gpu_tree.smem_nodes * sizeof(" ++ flatStruct ++ ");"
        , "            " ++ kernName ++ "<0><<<_gs, _bs, _smem>>>(" ++ kernCallArgs ++ ");"
        , "        }"
        , "        gib_cuda_check(cudaGetLastError(), \"" ++ kernName ++ " launch\");"
        , "        gib_cuda_check(cudaDeviceSynchronize(), \"" ++ kernName ++ " sync\");"
        ] ++ fbBase ++
        [ "        }"
        , "    }"
        , "    for (; " ++ cidStr idxV ++ " < " ++ cidStr endV ++ "; " ++ cidStr idxV ++ "++) {"
        ] ++ fbStep ++
        [ "    }"
        ] ++ fbBase ++
        [ "}" ]

    Nothing -> do
      -- Plain data-parallel vector loop (e.g. vmap_math)
      let kernName = cidStr funName ++ "_cuda_kernel"
          kernCallArgs = L.intercalate ", " [ cidStr v | (v, _) <- funArgs ]
      kernStepLines <- emitTail True True Nothing venv fenv sortFns (vliStepBody vli) funRetTy 8
      pure $ unlines $
        [ "__global__ void __launch_bounds__(256) " ++ kernName ++ "(" ++ argsS ++ ") {"
        , "    GibInt _gib_gid = (GibInt)blockIdx.x * (GibInt)blockDim.x + (GibInt)threadIdx.x;"
        , "    " ++ cidStr idxV ++ " += _gib_gid;"
        , "    if (" ++ cidStr idxV ++ " < " ++ cidStr endV ++ ") {"
        ] ++ kernStepLines ++
        [ "    }"
        , "}"
        , ""
        , emitTy funRetTy ++ " " ++ cidStr funName ++ "(" ++ argsS ++ ") {"
        , "    GibInt _gib_n = " ++ cidStr endV ++ " - " ++ cidStr idxV ++ ";"
        , "    if (_gib_n >= gib_cuda_threshold()" ++ noAliasCond ++ ") {"
        , "        gib_cuda_prefetch_all();"
        , "        int _bs = gib_cuda_block_size();"
        , "        int _gs = (int)((_gib_n + _bs - 1) / _bs);"
        , "        " ++ kernName ++ "<<<_gs, _bs>>>(" ++ kernCallArgs ++ ");"
        , "        gib_cuda_check(cudaGetLastError(), \"" ++ kernName ++ " launch\");"
        , "        gib_cuda_check(cudaDeviceSynchronize(), \"" ++ kernName ++ " sync\");"
        ] ++ fbBase ++
        [ "    }"
        , "    for (; " ++ cidStr idxV ++ " < " ++ cidStr endV ++ "; " ++ cidStr idxV ++ "++) {"
        ] ++ fbStep ++
        [ "    }"
        ] ++ fbBase ++
        [ "}" ]

-- | Emit kernel step body replacing calls to FlatTreeFn with `<fn>_gpu<LAYOUT_MODE>`.
emitKernelStepWithFlatTree :: M.Map Var FlatTreeFn -> Var -> VEnv -> FEnv -> S.Set Var -> Tail -> Int -> PassM [String]
emitKernelStepWithFlatTree flatFns treeCurV venv fenv sortFns tl n = case tl of
  RetValsT [] -> pure []
  LetCallT _ [(e', CursorTy), (v', vTy)] rator (_ : VarTriv c : rest) bod
    | M.member rator flatFns && c == treeCurV -> do
        let argsStr = L.intercalate ", " $
              [ "_gib_tree", "_gib_smem_raw", "0" ] ++ map (emitTriv venv) rest
            pre = [ ind n ++ "GibCursor " ++ cidStr e' ++ " = NULL;"
                  , ind n ++ emitTy vTy ++ " " ++ cidStr v' ++ " = " ++ cidStr rator ++ "_gpu<LAYOUT_MODE>(" ++ argsStr ++ ");" ]
            venv' = M.fromList [(e', CursorTy), (v', vTy)] `M.union` venv
        bod' <- emitKernelStepWithFlatTree flatFns treeCurV venv' fenv sortFns bod n
        pure (pre ++ bod')
  LetCallT _ bnds rator rnds bod -> do
    let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
        callExpr = cidStr rator ++ "(" ++ argsStr ++ ")"
        venv' = M.fromList bnds `M.union` venv
    pre <- emitSimpleCallBind bnds rator callExpr fenv n
    bod' <- emitKernelStepWithFlatTree flatFns treeCurV venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim True venv fenv sortFns bnds prm rnds n
    bod' <- emitKernelStepWithFlatTree flatFns treeCurV venv' fenv sortFns bod n
    pure (pre ++ bod')
  LetTrivT (v, ty, tr) bod -> do
    let venv' = M.insert v ty venv
    bod' <- emitKernelStepWithFlatTree flatFns treeCurV venv' fenv sortFns bod n
    pure ((ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";") : bod')
  LetIfT bnds (tst, conT, elsT) bod -> do
    let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
        venv' = M.fromList bnds `M.union` venv
    cLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns conT bnds) (ProdTy (map snd bnds)) (n + 4)
    eLines <- emitTail True False Nothing venv fenv sortFns (rewriteReturns elsT bnds) (ProdTy (map snd bnds)) (n + 4)
    bLines <- emitKernelStepWithFlatTree flatFns treeCurV venv' fenv sortFns bod n
    pure $ decls ++ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"] ++ bLines
  _ -> emitTail True True Nothing venv fenv sortFns tl (ProdTy []) n

--------------------------------------------------------------------------------
-- * General L4 Tail & Primitive Emission (Host + Device)

ind :: Int -> String
ind n = replicate n ' '

emitTriv :: VEnv -> Triv -> String
emitTriv _ tr = case tr of
  VarTriv v      -> cidStr v
  IntTriv i      -> show i ++ "LL"
  CharTriv c     -> show c
  FloatTriv d    -> printf "%.9gf" d
  BoolTriv True  -> "true"
  BoolTriv False -> "false"
  TagTriv t      -> show t
  SymTriv s      -> show s
  ProdTriv ts    -> "{" ++ L.intercalate ", " (map (emitTriv M.empty) ts) ++ "}"
  ProjTriv i t   -> "(" ++ emitTriv M.empty t ++ ").field" ++ show i

emitMul :: Multiplicity -> String
emitMul mul = case mul of
  BigInfinite -> "gib_get_biginf_init_chunk_size()"
  Infinite    -> "gib_get_inf_init_chunk_size()"
  Bounded n   -> show n

emitTail :: Bool -> Bool -> Maybe (Var, [(Var, Ty)]) -> VEnv -> FEnv -> S.Set Var -> Tail -> Ty -> Int -> PassM [String]
emitTail isDev isVoidLoop tcoCtx venv fenv sortFns tl retTy n = case tl of
  EndOfMain -> pure []

  RetValsT [] -> pure $ if isVoidLoop then [] else [ind n ++ "return 0;"]
  RetValsT [tr] ->
    if isVoidLoop then pure []
    else case retTy of
      ProdTy [_] -> pure [ind n ++ "return (" ++ emitTy retTy ++ ") {" ++ emitTriv venv tr ++ "};"]
      _          -> pure [ind n ++ "return " ++ emitTriv venv tr ++ ";"]
  RetValsT ts ->
    if isVoidLoop then pure []
    else pure [ind n ++ "return (" ++ emitTy retTy ++ ") {" ++ L.intercalate ", " (map (emitTriv venv) ts) ++ "};"]

  AssnValsT ls mb -> do
    let assigns = [ ind n ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";" | (v, _, tr) <- ls ]
    rest <- maybe (pure []) (\b -> emitTail isDev isVoidLoop tcoCtx venv fenv sortFns b retTy n) mb
    pure (assigns ++ rest)

  TailCall ratr rnds
    | Just (tcoFn, tcoParams) <- tcoCtx
    , ratr == tcoFn ->
        pure (emitTcoJump venv tcoParams rnds n)
    | otherwise ->
        let argsStr = L.intercalate ", " (map (emitTriv venv) rnds)
        in pure [ind n ++ "return " ++ cidStr ratr ++ "(" ++ argsStr ++ ");"]

  Goto lbl -> pure [ind n ++ "goto " ++ cidStr lbl ++ ";"]

  ErrT msg ->
    if isDev
    then pure [ind n ++ "/* err: " ++ msg ++ " */ return (" ++ emitTy retTy ++ "){};"]
    else pure [ind n ++ "fprintf(stderr, \"%s\\n\", " ++ show msg ++ "); exit(1);"]

  LetTrivT (v, ty, tr) bod -> do
    let venv' = M.insert v ty venv
    bod' <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
    pure ((ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = " ++ emitTriv venv tr ++ ";") : bod')

  LetIfT bnds (tst, conT, elsT) bod -> do
    let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
        venv' = M.fromList bnds `M.union` venv
    cLines <- emitTail isDev isVoidLoop Nothing venv fenv sortFns (rewriteReturns conT bnds) (ProdTy (map snd bnds)) (n + 4)
    eLines <- emitTail isDev isVoidLoop Nothing venv fenv sortFns (rewriteReturns elsT bnds) (ProdTy (map snd bnds)) (n + 4)
    bLines <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
    pure $ decls ++ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"] ++ bLines

  IfT tst conT elsT -> do
    cLines <- emitTail isDev isVoidLoop tcoCtx venv fenv sortFns conT retTy (n + 4)
    eLines <- emitTail isDev isVoidLoop tcoCtx venv fenv sortFns elsT retTy (n + 4)
    pure $ [ind n ++ "if (" ++ emitTriv venv tst ++ ") {"] ++ cLines ++ [ind n ++ "} else {"] ++ eLines ++ [ind n ++ "}"]

  LetUnpackT bnds ptr bod -> do
    let unpacks = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ " = *((" ++ emitTy ty ++ " *)((char *)" ++ cidStr ptr ++ " + " ++ show (i * 8) ++ "));"
                  | ((v, ty), i) <- zip bnds [0 :: Int ..] ]
        venv' = M.fromList bnds `M.union` venv
    bod' <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
    pure (unpacks ++ bod')

  LetAllocT lhs vals bod -> do
    let sz = length vals * 8
        allocLine = ind n ++ "GibPtr " ++ cidStr lhs ++ " = (GibPtr)gib_alloc(" ++ show sz ++ ");"
        writes = [ ind n ++ "*((" ++ emitTy ty ++ " *)((char *)" ++ cidStr lhs ++ " + " ++ show (i * 8) ++ ")) = " ++ emitTriv venv tr ++ ";"
                 | ((ty, tr), i) <- zip vals [0 :: Int ..] ]
        venv' = M.insert lhs PtrTy venv
    bod' <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
    pure (allocLine : writes ++ bod')

  LetAvailT _ bod -> emitTail isDev isVoidLoop tcoCtx venv fenv sortFns bod retTy n

  LetArenaT lhs bod -> do
    let venv' = M.insert lhs ArenaTy venv
    bod' <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
    pure ((ind n ++ "GibArena* " ++ cidStr lhs ++ " = gib_alloc_arena();") : bod')

  LetTimedT isIter bnds timed bod -> do
    let decls = [ ind n ++ emitTy ty ++ " " ++ cidStr v ++ ";" | (v, ty) <- bnds ]
        venv' = M.fromList bnds `M.union` venv
    tLines <- emitTail False False Nothing venv fenv sortFns (rewriteReturns timed bnds) (ProdTy (map snd bnds)) (n + 8)
    bLines <- emitTail False False tcoCtx venv' fenv sortFns bod retTy n
    if isIter
      then pure $ decls ++
        [ ind n ++ "uint64_t _gib_iters = (uint64_t)gib_get_iters_param();"
        , ind n ++ "double *_gib_times = (double *)malloc(_gib_iters * sizeof(double));"
        , ind n ++ "struct timespec _gib_t0, _gib_t1;"
        , ind n ++ "double _gib_batch = 0.0;"
        , ind n ++ "for (uint64_t _gib_it = 0; _gib_it < _gib_iters; _gib_it++) {"
        , ind n ++ "    clock_gettime(CLOCK_MONOTONIC, &_gib_t0);"
        ] ++ tLines ++
        [ ind n ++ "    clock_gettime(CLOCK_MONOTONIC, &_gib_t1);"
        , ind n ++ "    _gib_times[_gib_it] = gib_difftimespecs(&_gib_t0, &_gib_t1);"
        , ind n ++ "    _gib_batch += _gib_times[_gib_it];"
        , ind n ++ "}"
        , ind n ++ "qsort(_gib_times, _gib_iters, sizeof(double), gib_compare_doubles);"
        , ind n ++ "printf(\"ITERS: %\" PRIu64 \"\\n\", _gib_iters);"
        , ind n ++ "printf(\"SIZE: %\" PRId64 \"\\n\", gib_get_size_param());"
        , ind n ++ "printf(\"BATCHTIME: %e\\n\", _gib_batch);"
        , ind n ++ "printf(\"SELFTIMED: %e\\n\", _gib_times[_gib_iters / 2]);"
        , ind n ++ "free(_gib_times);"
        ] ++ bLines
      else pure $ decls ++
        [ ind n ++ "struct timespec _gib_t0, _gib_t1;"
        , ind n ++ "clock_gettime(CLOCK_MONOTONIC, &_gib_t0);"
        ] ++ tLines ++
        [ ind n ++ "clock_gettime(CLOCK_MONOTONIC, &_gib_t1);"
        , ind n ++ "printf(\"SELFTIMED: %e\\n\", gib_difftimespecs(&_gib_t0, &_gib_t1));"
        ] ++ bLines

  Switch lbl tr alts mbDef -> do
    let (casesList, defTail) = case mbDef of
          Just d  -> (normAlts alts, d)
          Nothing -> let xs = normAlts alts in (L.init xs, snd (last xs))
    caseLines <- concat <$> mapM (\(lblStr, t) -> do
      ls <- emitTail isDev isVoidLoop tcoCtx venv fenv sortFns t retTy (n + 8)
      pure $ [ind (n+4) ++ "case " ++ lblStr ++ ": {"] ++ ls ++ [ind (n+8) ++ "break;", ind (n+4) ++ "}"]
      ) casesList
    defLines <- emitTail isDev isVoidLoop tcoCtx venv fenv sortFns defTail retTy (n + 8)
    pure $ [ ind n ++ cidStr lbl ++ ": ;"
           , ind n ++ "switch (" ++ emitTriv venv tr ++ ") {"
           ] ++ caseLines ++
           [ ind (n+4) ++ "default: {" ] ++ defLines ++
           [ ind (n+8) ++ "break;", ind (n+4) ++ "}", ind n ++ "}" ]

  LetCallT False bnds ratr rnds (RetValsT retTrivs)
    | Just (tcoFn, tcoParams) <- tcoCtx
    , ratr == tcoFn
    , map (VarTriv . fst) bnds == retTrivs ->
        pure (emitTcoJump venv tcoParams rnds n)

  LetCallT _async bnds ratr rnds bod -> do
    let argsStr = L.intercalate ", " $
          if S.member ratr sortFns
          then map (\r -> "&" ++ emitTriv venv r) rnds
          else map (emitTriv venv) rnds
        callExpr = cidStr ratr ++ "(" ++ argsStr ++ ")"
        venv' = M.fromList bnds `M.union` venv
    pre  <- emitSimpleCallBind bnds ratr callExpr fenv n
    bod' <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
    pure (pre ++ bod')

  LetPrimCallT bnds prm rnds bod -> do
    let venv' = M.fromList bnds `M.union` venv
    pre  <- emitPrim isDev venv fenv sortFns bnds prm rnds n
    bod' <- emitTail isDev isVoidLoop tcoCtx venv' fenv sortFns bod retTy n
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
-- * Primitive emission

readScalarFn :: L3.Scalar -> String
readScalarFn s = case s of
  L3.IntS   -> "gib_cuda_read_int"
  L3.FloatS -> "gib_cuda_read_float"
  L3.BoolS  -> "gib_cuda_read_bool"
  L3.CharS  -> "gib_cuda_read_char"
  L3.SymS   -> "gib_cuda_read_sym"

writeScalarFn :: L3.Scalar -> String
writeScalarFn s = case s of
  L3.IntS   -> "gib_cuda_write_int"
  L3.FloatS -> "gib_cuda_write_float"
  L3.BoolS  -> "gib_cuda_write_bool"
  L3.CharS  -> "gib_cuda_write_char"
  L3.SymS   -> "gib_cuda_write_sym"

emitPrim :: Bool -> VEnv -> FEnv -> S.Set Var -> [(Var, Ty)] -> Prim -> [Triv] -> Int -> PassM [String]
emitPrim isDev venv _fenv _sortFns bnds prm rnds n =
  let binop op =
        let [(outV, outT)] = bnds; [l, r] = rnds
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
    SizeParam -> let [(outV, outT)] = bnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = gib_get_size_param();"]
    EqBenchProgP str -> let [(outV, outT)] = bnds in
      pure [ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = strcmp(" ++ show str ++ ", gib_read_bench_prog_param()) == 0;"]

    WriteTag -> let [(outV, _)] = bnds; [t, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_cuda_write_tag(" ++ cidStr cur ++ ", " ++ emitTriv venv t ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + 1;" ]
    ReadTag -> let [(tagV, _), (curV, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ "GibPackedTag " ++ cidStr tagV ++ " = gib_cuda_read_tag(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + 1;" ]
    WriteScalar s -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ writeScalarFn s ++ "(" ++ cidStr cur ++ ", " ++ emitTriv venv val ++ ");"
           , ind n ++ "GibCursor " ++ cidStr outV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy (scalarToTy s) ++ ");" ]
    ReadScalar s -> let [(valV, valTy), (curV, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ emitTy valTy ++ " " ++ cidStr valV ++ " = " ++ readScalarFn s ++ "(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr curV ++ " = " ++ cidStr cur ++ " + sizeof(" ++ emitTy (scalarToTy s) ++ ");" ]
    ReadCursor -> let [(next, _), (afternext, _)] = bnds; [VarTriv cur] = rnds in
      pure [ ind n ++ "GibCursor " ++ cidStr next ++ " = gib_cuda_read_cursor(" ++ cidStr cur ++ ");"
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
      pure [ ind n ++ "uintptr_t " ++ cidStr tg ++ " = gib_cuda_read_uintptr(" ++ cidStr cur ++ ");"
           , ind n ++ "GibCursor " ++ cidStr next ++ " = (GibCursor)GIB_UNTAG(" ++ cidStr tg ++ ");"
           , ind n ++ "GibCursor " ++ cidStr afternext ++ " = " ++ cidStr cur ++ " + 8;"
           , ind n ++ "uint16_t " ++ cidStr tag ++ " = GIB_GET_TAG(" ++ cidStr tg ++ ");" ]
    WriteTaggedCursor -> let [(outV, _)] = bnds; [val, VarTriv cur] = rnds in
      pure [ ind n ++ "gib_cuda_write_uintptr(" ++ cidStr cur ++ ", (uintptr_t)(" ++ emitTriv venv val ++ "));"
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
    FreeBuffer -> let [_, _, VarTriv endr] = rnds in
      pure [ ind n ++ "gib_free_region(" ++ cidStr endr ++ ");" ]
    BoundsCheck -> let [IntTriv i, VarTriv bound, VarTriv cur] = rnds in
      pure [ ind n ++ "if ((" ++ cidStr cur ++ " + " ++ show i ++ ") > " ++ cidStr bound ++ ") { gib_grow_region(&" ++ cidStr cur ++ ", &" ++ cidStr bound ++ "); }" ]
    BoundsCheckVector ->
      let conds = [ "((" ++ cidStr cur ++ " + " ++ show i ++ ") > " ++ cidStr bound ++ ")" | ProdTriv [IntTriv i, VarTriv bound, VarTriv cur] <- rnds ]
          grows = [ "gib_grow_region(&" ++ cidStr cur ++ ", &" ++ cidStr bound ++ ");" | ProdTriv [_, VarTriv bound, VarTriv cur] <- rnds ]
      in pure [ ind n ++ "if (" ++ L.intercalate " || " conds ++ ") { " ++ unwords grows ++ " }" ]
    IndirectionBarrier tycon -> let [VarTriv a, VarTriv b, VarTriv c, VarTriv d] = rnds in
      pure [ ind n ++ "gib_indirection_barrier(" ++ cidStr a ++ ", " ++ cidStr b ++ ", " ++ cidStr c ++ ", " ++ cidStr d ++ ", " ++ tycon ++ "_T);" ]
    BumpArenaRefCount -> pure []
    SizeOfPacked -> let [(v, _)] = bnds; [VarTriv s, VarTriv e] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = (GibInt)(" ++ cidStr e ++ " - " ++ cidStr s ++ ");" ]
    SizeOfScalar -> let [(v, _)] = bnds; [tr] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr v ++ " = (GibInt)sizeof(" ++ emitTriv venv tr ++ ");" ]
    GetFirstWord -> let [(v, t)] = bnds; [ptr] = rnds in
      pure [ ind n ++ emitTy t ++ " " ++ cidStr v ++ "; memcpy(&" ++ cidStr v ++ ", " ++ emitTriv venv ptr ++ ", sizeof(" ++ emitTy t ++ "));" ]

    VAllocP elty -> let [(outV, _)] = bnds; [i] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_alloc(" ++ emitTriv venv i ++ ", sizeof(" ++ emitTy elty ++ "));" ]
    VFreeP _ -> let [v] = rnds in
      pure [ ind n ++ "gib_vector_free(" ++ emitTriv venv v ++ ");" ]
    VFree2P _ -> let [v] = rnds in
      pure [ ind n ++ "gib_vector_free(" ++ emitTriv venv v ++ ");" ]
    VLengthP _ -> let [(outV, _)] = bnds; [v] = rnds in
      pure [ ind n ++ "GibInt " ++ cidStr outV ++ " = gib_cuda_vec_length(" ++ emitTriv venv v ++ ");" ]
    VNthP elty -> let [(outV, outT)] = bnds; [v, i] = rnds in
      pure [ ind n ++ emitTy outT ++ " " ++ cidStr outV ++ " = gib_cuda_vec_nth<" ++ emitTy elty ++ ">(" ++ emitTriv venv v ++ ", " ++ emitTriv venv i ++ ");" ]
    InplaceVUpdateP elty -> let [(outV, _)] = bnds; [v, i, val] = rnds in
      pure [ ind n ++ "gib_cuda_vec_set<" ++ emitTy elty ++ ">(" ++ emitTriv venv v ++ ", " ++ emitTriv venv i ++ ", " ++ emitTriv venv val ++ ");"
           , ind n ++ "GibVector* " ++ cidStr outV ++ " = " ++ emitTriv venv v ++ ";" ]
    VSliceP _ -> let [(outV, _)] = bnds; [from, to, v] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_slice(" ++ emitTriv venv from ++ ", " ++ emitTriv venv to ++ ", " ++ emitTriv venv v ++ ");" ]
    VConcatP _ -> let [(outV, _)] = bnds; [v] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_concat(" ++ emitTriv venv v ++ ");" ]
    VSortP _ -> let [(outV, _)] = bnds; [v, fp] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_copy(" ++ emitTriv venv v ++ "); gib_vector_inplace_sort(" ++ cidStr outV ++ ", " ++ emitTriv venv fp ++ ");" ]
    InplaceVSortP _ -> let [(outV, _)] = bnds; [v, fp] = rnds in
      pure [ ind n ++ "gib_vector_inplace_sort(" ++ emitTriv venv v ++ ", " ++ emitTriv venv fp ++ ");"
           , ind n ++ "GibVector* " ++ cidStr outV ++ " = " ++ emitTriv venv v ++ ";" ]
    VMergeP _ -> let [(outV, _)] = bnds; [v1, v2] = rnds in
      pure [ ind n ++ "GibVector* " ++ cidStr outV ++ " = gib_vector_merge(" ++ emitTriv venv v1 ++ ", " ++ emitTriv venv v2 ++ ");" ]

    PrintInt -> let [a] = rnds in pure [ind n ++ "printf(\"%\" PRId64, " ++ emitTriv venv a ++ ");"]
    PrintChar -> let [a] = rnds in pure [ind n ++ "printf(\"%c\", " ++ emitTriv venv a ++ ");"]
    PrintFloat -> let [a] = rnds in pure [ind n ++ "printf(\"%.2f\", " ++ emitTriv venv a ++ ");"]
    PrintBool -> let [a] = rnds in pure [ind n ++ "printf(\"%s\", " ++ emitTriv venv a ++ " ? \"True\" : \"False\");"]
    PrintSym -> let [a] = rnds in pure [ind n ++ "gib_print_symbol(" ++ emitTriv venv a ++ ");"]
    PrintString s -> pure [ind n ++ "fputs(" ++ show s ++ ", stdout);"]
    ReadInt -> let [(v, _)] = bnds in pure [ind n ++ "GibInt " ++ cidStr v ++ " = 0; scanf(\"%\" SCNd64, &" ++ cidStr v ++ ");"]

    _ -> let _ = isDev in
      pure [ind n ++ "/* unhandled prim: " ++ show prm ++ " */"]

--------------------------------------------------------------------------------
-- * Main

emitMain :: Config -> FEnv -> Maybe MainExp -> PassM String
emitMain _cfg fenv mtal = case mtal of
  Nothing -> pure "int main(int argc, char **argv) { (void)argc; (void)argv; return 0; }"
  Just (PrintExp tl) -> do
    bodyLines <- emitTail False False Nothing M.empty fenv S.empty tl IntTy 4
    pure $ unlines $
      [ "int main(int argc, char **argv) {"
      , "    gib_init(argc, argv);"
      , "    info_table_initialize();"
      , "    symbol_table_initialize();"
      , "    gib_cuda_init_once();"
      ] ++ bodyLines ++
      [ "    gib_exit();"
      , "    return 0;"
      , "}"
      ]
