module KDRangeBatch where

import Gibbon.Vector

-- Packed 3D k-d tree: two-non-tail-call spherical range count per query
data KDTree = KDLeaf Float Float Float
            | KDNode Int Float Float Float Float KDTree KDTree

buildKD :: Int -> Int -> Float -> Float -> Float -> Float -> Float -> Float -> KDTree
buildKD d seed xlo xhi ylo yhi zlo zhi =
  let mx = (xlo .+. xhi) .*. 0.5
      my = (ylo .+. yhi) .*. 0.5
      mz = (zlo .+. zhi) .*. 0.5
  in if d <= 0
     then KDLeaf mx my mz
     else
       let axis = mod d 3
       in if axis == 0
          then KDNode 0 mx mx my mz
                 (buildKD (d - 1) (seed * 2 + 1) xlo mx ylo yhi zlo zhi)
                 (buildKD (d - 1) (seed * 2 + 2) mx xhi ylo yhi zlo zhi)
          else if axis == 1
          then KDNode 1 my mx my mz
                 (buildKD (d - 1) (seed * 2 + 1) xlo xhi ylo my zlo zhi)
                 (buildKD (d - 1) (seed * 2 + 2) xlo xhi my yhi zlo zhi)
          else KDNode 2 mz mx my mz
                 (buildKD (d - 1) (seed * 2 + 1) xlo xhi ylo yhi zlo mz)
                 (buildKD (d - 1) (seed * 2 + 2) xlo xhi ylo yhi mz zhi)

sqDist :: Float -> Float -> Float -> Float -> Float -> Float -> Float
sqDist x1 y1 z1 x2 y2 z2 =
  let dx = x1 .-. x2
      dy = y1 .-. y2
      dz = z1 .-. z2
  in (dx .*. dx) .+. (dy .*. dy) .+. (dz .*. dz)

-- Two sequential non-tail recursive calls (cannot be eliminated by TCO alone)
rangeCount :: KDTree -> Float -> Float -> Float -> Float -> Int
rangeCount t qx qy qz r2 =
  case t of
    KDLeaf px py pz ->
      let d2 = sqDist qx qy qz px py pz
      in if d2 .<=. r2 then 1 else 0
    KDNode axis split px py pz left right ->
      let d2    = sqDist qx qy qz px py pz
          here  = if d2 .<=. r2 then 1 else 0
          qval  = if axis == 0 then qx else (if axis == 1 then qy else qz)
          diff  = qval .-. split
          diff2 = diff .*. diff
      in if diff .<. 0.0
         then
           let c1 = rangeCount left qx qy qz r2
           in if diff2 .<=. r2
              then
                let c2 = rangeCount right qx qy qz r2
                in here + c1 + c2
              else here + c1
         else
           let c1 = rangeCount right qx qy qz r2
           in if diff2 .<=. r2
              then
                let c2 = rangeCount left qx qy qz r2
                in here + c1 + c2
              else here + c1

rangeBatch :: KDTree -> Vector Float -> Float -> Vector Int -> Int -> Int -> Vector Int
rangeBatch t queries r2 out idx end =
  if idx == end
  then out
  else
    let base = idx * 3
        qx   = vnth queries base
        qy   = vnth queries (base + 1)
        qz   = vnth queries (base + 2)
        cnt  = rangeCount t qx qy qz r2
        out1 = inplacevupdate out idx cnt
    in rangeBatch t queries r2 out1 (idx + 1) end

fillPts :: Vector Float -> Int -> Int -> Vector Float
fillPts v idx end =
  if idx == end
  then v
  else
    let val = (intToFloat (mod (idx * 73 + 29) 1000)) .*. 0.001
        v1  = inplacevupdate v idx val
    in fillPts v1 (idx + 1) end

sumInts :: Vector Int -> Int -> Int -> Int -> Int
sumInts v idx end acc =
  if idx == end
  then acc
  else sumInts v (idx + 1) end (acc + vnth v idx)

gibbon_main =
  let depth = 10
      nq    = 500000
      r2    = 0.04
      tree  = buildKD depth 1 0.0 1.0 0.0 1.0 0.0 1.0
      q0 :: Vector Float
      q0    = valloc (nq * 3)
      q     = fillPts q0 0 (nq * 3)
      out0 :: Vector Int
      out0  = valloc nq
      out   = iterate (rangeBatch tree q r2 out0 0 nq)
      total = sumInts out 0 nq 0
  in total
