module DtFusedReduce where

import Gibbon.Vector

-- Packed Decision Tree (same depth-12 tree as dt_batch.hs)
data DTree = DLeaf Int
           | DSplit Int Float DTree DTree

buildDTree :: Int -> Int -> DTree
buildDTree d seed =
  if d <= 0
  then DLeaf (mod seed 7)
  else
    let feat = mod seed 4
        thr  = (intToFloat (mod (seed * 37 + 13) 1000)) .*. 0.001
    in DSplit feat thr
              (buildDTree (d - 1) (seed * 2 + 1))
              (buildDTree (d - 1) (seed * 2 + 2))

predictOne :: DTree -> Float -> Float -> Float -> Float -> Int
predictOne tr x0 x1 x2 x3 =
  case tr of
    DLeaf c -> c
    DSplit feat thr l r ->
      let v = if feat == 0 then x0
              else if feat == 1 then x1
              else if feat == 2 then x2
              else x3
      in if v .<. thr
         then predictOne l x0 x1 x2 x3
         else predictOne r x0 x1 x2 x3

-- Fused Map-Reduce: classifies 2,000,000 queries on packed DTree and sums predictions
-- with ZERO intermediate output vector!
predictSum :: DTree -> Vector Float -> Vector Float -> Vector Float -> Vector Float -> Int -> Int -> Int -> Int
predictSum tr x0 x1 x2 x3 i n acc =
  if i >= n
  then acc
  else
    let p = predictOne tr (vnth x0 i) (vnth x1 i) (vnth x2 i) (vnth x3 i)
    in predictSum tr x0 x1 x2 x3 (i + 1) n (acc + p)

fillFeat :: Int -> Vector Float -> Int -> Int -> Vector Float
fillFeat salt v i n =
  if i >= n
  then v
  else
    let val = (intToFloat (mod (i * salt + 17) 1000)) .*. 0.001
        v1  = inplacevupdate v i val
    in fillFeat salt v1 (i + 1) n

gibbon_main =
  let n  = 2000000
      tr = buildDTree 12 1
      x0 = fillFeat 13 (valloc n) 0 n
      x1 = fillFeat 29 (valloc n) 0 n
      x2 = fillFeat 43 (valloc n) 0 n
      x3 = fillFeat 59 (valloc n) 0 n
      total = iterate (predictSum tr x0 x1 x2 x3 0 n 0)
  in total
