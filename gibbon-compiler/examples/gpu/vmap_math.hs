module VMapMath where

import Gibbon.Vector

-- Compute-intensive floating-point kernel (16 iterations of sqrt/poly per element)
heavyKernel :: Float -> Int -> Float
heavyKernel x k =
  if k <= 0
  then x
  else
    let y = sqrt (x .*. x .+. 1.25) .+. (x .*. 0.5)
    in heavyKernel (y .*. 0.5) (k - 1)

fillInput :: Vector Float -> Int -> Int -> Vector Float
fillInput v idx end =
  if idx == end
  then v
  else
    let val = (intToFloat (mod (idx * 31 + 7) 1000)) .*. 0.001
        v1  = inplacevupdate v idx val
    in fillInput v1 (idx + 1) end

mapHeavy :: Vector Float -> Vector Float -> Int -> Int -> Vector Float
mapHeavy inp out idx end =
  if idx == end
  then out
  else
    let x    = vnth inp idx
        y    = heavyKernel x 16
        out1 = inplacevupdate out idx y
    in mapHeavy inp out1 (idx + 1) end

sumCheck :: Vector Float -> Int -> Int -> Int -> Int
sumCheck v idx end acc =
  if idx == end
  then acc
  else sumCheck v (idx + 1) end (acc + floatToInt (vnth v idx .*. 100.0))

gibbon_main =
  let n = 4000000
      inp0 :: Vector Float
      inp0 = valloc n
      inp  = fillInput inp0 0 n
      out0 :: Vector Float
      out0 = valloc n
      out  = iterate (mapHeavy inp out0 0 n)
      chk  = sumCheck out 0 10000 0
  in chk
