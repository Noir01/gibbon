module VmapFusedReduce where

import Gibbon.Vector

-- 16 recursive sqrtf steps per element (identical to vmap_math.hs)
heavyKernel :: Float -> Int -> Float
heavyKernel x k =
  if k <= 0
  then x
  else heavyKernel (sqrt (x .+. 1.25)) (k - 1)

-- Fused Map-Reduce: 4M float heavyKernel + Int conversion summed in registers via __shfl_down_sync!
vmapSum :: Vector Float -> Int -> Int -> Int -> Int
vmapSum inp i n acc =
  if i >= n
  then acc
  else
    let y = floatToInt (heavyKernel (vnth inp i) 16 .*. 100.0)
    in vmapSum inp (i + 1) n (acc + y)

fillIn :: Vector Float -> Int -> Int -> Vector Float
fillIn v i n =
  if i >= n
  then v
  else
    let val = intToFloat (mod i 1000) .*. 0.01
        v1  = inplacevupdate v i val
    in fillIn v1 (i + 1) n

gibbon_main =
  let n   = 4000000
      inp = fillIn (valloc n) 0 n
      total = iterate (vmapSum inp 0 n 0)
  in total
