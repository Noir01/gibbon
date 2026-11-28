module TreeFold where

data Tree = Leaf Int
          | Node Int Tree Tree

buildTree :: Int -> Int -> Tree
buildTree d seed =
  if d <= 0
  then Leaf seed
  else Node (mod seed 97) (buildTree (d - 1) (seed * 2 + 1)) (buildTree (d - 1) (seed * 2 + 2))

leafWork :: Int -> Int -> Int
leafWork x k =
  if k <= 0
  then x
  else leafWork (mod (x * 1103515245 + 12345) 2147483647) (k - 1)

-- Right-before-left order causes Gibbon's RouteEnds/InsertRAN pass to attach
-- O(1) Random Access Nodes (RANs) to every Node automatically!
sumTree :: Tree -> Int
sumTree t =
  case t of
    Leaf x -> leafWork x 32
    Node v l r ->
      let b = sumTree r
          a = sumTree l
      in v + a + b

gibbon_main =
  let t = buildTree 20 1
      s = iterate (sumTree t)
  in s
