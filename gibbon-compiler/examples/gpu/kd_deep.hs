module KDDeep where

import Gibbon.Vector

-- Deep 3D k-d tree: depth 15 (65,535 nodes), 500k queries
-- Exceeds 48 KB shared memory and L1 cache so layout locality + stackless BB dominate.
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

nnSearch :: KDTree -> Float -> Float -> Float -> Float -> Float
nnSearch t qx qy qz best =
  case t of
    KDLeaf px py pz ->
      let d2 = sqDist qx qy qz px py pz
      in if d2 .<. best then d2 else best
    KDNode axis split px py pz left right ->
      let d2    = sqDist qx qy qz px py pz
          best1 = if d2 .<. best then d2 else best
          qval  = if axis == 0 then qx else (if axis == 1 then qy else qz)
          diff  = qval .-. split
          diff2 = diff .*. diff
      in if diff .<. 0.0
         then
           let best2 = nnSearch left qx qy qz best1
           in if diff2 .<. best2
              then nnSearch right qx qy qz best2
              else best2
         else
           let best2 = nnSearch right qx qy qz best1
           in if diff2 .<. best2
              then nnSearch left qx qy qz best2
              else best2

nnBatch :: KDTree -> Vector Float -> Vector Float -> Int -> Int -> Vector Float
nnBatch t queries out idx end =
  if idx == end
  then out
  else
    let base = idx * 3
        qx   = vnth queries base
        qy   = vnth queries (base + 1)
        qz   = vnth queries (base + 2)
        d2   = nnSearch t qx qy qz 1000000.0
        out1 = inplacevupdate out idx d2
    in nnBatch t queries out1 (idx + 1) end

fillPts :: Vector Float -> Int -> Int -> Vector Float
fillPts v idx end =
  if idx == end
  then v
  else
    let val = (intToFloat (mod (idx * 73 + 29) 1000)) .*. 0.001
        v1  = inplacevupdate v idx val
    in fillPts v1 (idx + 1) end

sumFloatsInt :: Vector Float -> Int -> Int -> Int -> Int
sumFloatsInt v idx end acc =
  if idx == end
  then acc
  else sumFloatsInt v (idx + 1) end (acc + floatToInt (vnth v idx .*. 10000.0))

gibbon_main =
  let depth = 15
      nq    = 500000
      tree  = buildKD depth 1 0.0 1.0 0.0 1.0 0.0 1.0
      q0 :: Vector Float
      q0    = valloc (nq * 3)
      q     = fillPts q0 0 (nq * 3)
      out0 :: Vector Float
      out0  = valloc nq
      out   = iterate (nnBatch tree q out0 0 nq)
      total = sumFloatsInt out 0 nq 0
  in total
