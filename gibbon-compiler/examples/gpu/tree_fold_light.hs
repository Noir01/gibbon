module TreeFoldLight where

-- Pure memory-bound single packed binary tree fold: depth 21 = 4,194,303 nodes, 0 extra leaf work!
data Tree = Leaf Int
          | Node Int Tree Tree

buildTree :: Int -> Int -> Tree
buildTree d seed =
  if d <= 0
  then Leaf seed
  else Node (mod seed 97) (buildTree (d - 1) (seed * 2 + 1)) (buildTree (d - 1) (seed * 2 + 2))

sumTree :: Tree -> Int
sumTree t =
  case t of
    Leaf x -> x
    Node v l r ->
      let b = sumTree r
          a = sumTree l
      in v + a + b

gibbon_main =
  let t = buildTree 21 1
      s = iterate (sumTree t)
  in s
