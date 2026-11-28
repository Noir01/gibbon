module DTSparse where

import Gibbon.Vector

-- Skewed/unbalanced decision tree (depth 28 on right spine, tiny left subtrees)
-- Exercises automatic Eytzinger -> BFS-AoS fallback when implicit heap array would blow up.
data DTree = Leaf Int
           | Split Int Float DTree DTree

buildSkew :: Int -> Int -> Int -> DTree
buildSkew d feat nfeats =
  if d <= 0
  then Leaf (mod feat 7)
  else
    let thresh = (intToFloat (mod (feat * 37 + d * 13) 100)) .*. 0.01
        nextF1 = mod (feat + 1) nfeats
        nextF2 = mod (feat + 3) nfeats
    in Split feat thresh (Leaf (mod nextF1 7)) (buildSkew (d - 1) nextF2 nfeats)

predictOne :: DTree -> Vector Float -> Int -> Int -> Int
predictOne t queries base nfeats =
  case t of
    Leaf cls -> cls
    Split feat thresh left right ->
      let v = vnth queries (base + feat)
      in if v .<. thresh
         then predictOne left queries base nfeats
         else predictOne right queries base nfeats

predictBatch :: DTree -> Vector Float -> Int -> Vector Int -> Int -> Int -> Vector Int
predictBatch t queries nfeats out idx end =
  if idx == end
  then out
  else
    let pred = predictOne t queries (idx * nfeats) nfeats
        out1 = inplacevupdate out idx pred
    in predictBatch t queries nfeats out1 (idx + 1) end

fillQueries :: Vector Float -> Int -> Int -> Vector Float
fillQueries q idx end =
  if idx == end
  then q
  else
    let val = (intToFloat (mod (idx * 17 + 11) 100)) .*. 0.01
        q1  = inplacevupdate q idx val
    in fillQueries q1 (idx + 1) end

sumVec :: Vector Int -> Int -> Int -> Int -> Int
sumVec v idx end acc =
  if idx == end
  then acc
  else sumVec v (idx + 1) end (acc + vnth v idx)

gibbon_main =
  let depth  = 28
      nfeats = 16
      nq     = 200000
      tree   = buildSkew depth 0 nfeats
      q0 :: Vector Float
      q0     = valloc (nq * nfeats)
      q      = fillQueries q0 0 (nq * nfeats)
      out0 :: Vector Int
      out0   = valloc nq
      out    = iterate (predictBatch tree q nfeats out0 0 nq)
      total  = sumVec out 0 nq 0
  in total
