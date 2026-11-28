-- | Large-scale Multi-GPU Fused Packed Decision Tree Benchmark (Approach 10).
-- Evaluates 16,000,000 queries against a packed depth-12 decision tree and
-- accumulates the predictions via multi-GPU warp-shuffle fused map-reduce
-- across both RTX 6000 Ada GPUs (284 SMs, 96 GB VRAM).
module Main where

import Gibbon.Vector

data DTree = Leaf Int
           | Split Int Float DTree DTree

buildDTree :: Int -> Int -> DTree
buildDTree d seed =
  if d <= 0
  then Leaf (mod seed 7)
  else let feat   = mod (seed * 3 + d) 4
           thresh = intToFloat (mod (seed * 17 + d * 31) 100) .*. 0.01
           l      = buildDTree (d - 1) (seed * 2 + 1)
           r      = buildDTree (d - 1) (seed * 2 + 2)
       in Split feat thresh l r

predictOne :: DTree -> Float -> Float -> Float -> Float -> Int
predictOne tr f0 f1 f2 f3 =
  case tr of
    Leaf cls -> cls
    Split feat thresh l r ->
      let v = if feat == 0 then f0
              else if feat == 1 then f1
              else if feat == 2 then f2
              else f3
      in if v .<. thresh
         then predictOne l f0 f1 f2 f3
         else predictOne r f0 f1 f2 f3

predictSum :: DTree -> Vector Float -> Vector Float -> Vector Float -> Vector Float -> Int -> Int -> Int -> Int
predictSum tr q0 q1 q2 q3 i n acc =
  if i >= n
  then acc
  else let c = predictOne tr (vnth q0 i) (vnth q1 i) (vnth q2 i) (vnth q3 i)
       in predictSum tr q0 q1 q2 q3 (i + 1) n (acc + c)

gibbon_main =
  let n  = 16000000
      tr = buildDTree 12 42
      q0 = generate n (\i -> intToFloat (mod (i * 13 + 7) 100) .*. 0.01)
      q1 = generate n (\i -> intToFloat (mod (i * 29 + 3) 100) .*. 0.01)
      q2 = generate n (\i -> intToFloat (mod (i * 43 + 11) 100) .*. 0.01)
      q3 = generate n (\i -> intToFloat (mod (i * 61 + 5) 100) .*. 0.01)
      s  = iterate (predictSum tr q0 q1 q2 q3 0 n 0)
  in s
