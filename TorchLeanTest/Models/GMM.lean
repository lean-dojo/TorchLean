/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GMM
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Gradient
public import TorchLean.Tensor.ConfiguredBinary
public meta import TorchLean.NN.Models.GMM
public meta import TorchLean.Tensor.ConfiguredBinary

/-!
# Gaussian mixtures: scores, likelihoods, tape gradients and EM

`TorchLean.GMM` against scikit-learn's `GaussianMixture` and PyTorch, with data and expected values
from `scripts/checks/classical_reference.py gmm`, run with NumPy 2.5.0, scikit-learn 1.7.2 and
PyTorch 2.13.0 on `numpy.random.default_rng(16)`.

* Forward: on a mixture of two components over two features and one over three, where the
  elimination of each covariance takes two steps, the scores are scikit-learn's
  `_estimate_weighted_log_prob` within `1e-12`, the responsibilities its `predict_proba` within
  `1e-12`, summing to one within `1e-15`, and the log-likelihood its `score_samples` within
  `1e-12`. In the pure interpreter the product of the pivots of `Factorization.eliminate` on the
  tape's operators (`GMM.entryOps`) on each covariance is NumPy's determinant within `1e-15`, and
  `Factorization.backSubstitute` after it, on each column of the identity, is `Tensor.inv?`
  within `1e-15`, as it is on the asymmetric `[[2, 1, 0.5], [-0.3, 1.5, 0.7], [0.2, -0.4, 3]]`,
  whose inverse differs from its transpose, and on `[[-1]]` and the indefinite `[[1, 2], [2, 1]]`,
  whose last pivots are negative.
  An asymmetric covariance, an indefinite one, weights summing to `0.9` and a zero weight are
  rejected.
* Cofactors: on each covariance and the asymmetric matrix `Factorization.determinant` on the tape's
  operators in the pure interpreter is `Tensor.det`, the same program in the scalar's own
  arithmetic, and `Factorization.inverseEntries` at its determinant is `Tensor.inv?`, bit for
  bit. They handle matrices that elimination without pivoting cannot: on the cyclic permutation
  `[[0, 1, 0], [0, 0, 1], [1, 0, 0]]`, whose first pivot is zero, the determinant is `1` and the
  inverse is the transpose, and on the singular `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]` the
  determinant is `0`. On `2^-530 I`, whose determinant `2^-1060` has a reciprocal that overflows to
  `+∞`, both give the inverse `2^530 I` exactly.
* Scale: one component of weight `1` and mean zero, over two features with covariance `c I`,
  where a determinant formed whole, its reciprocal or the pullback of the reciprocal leaves
  binary64's range, and over one feature. At `c = 2^400` and the point `(2^400, 0)` from the mean,
  where the quadratic form is `2^400`, the score is `-2^399`, the rounding of the exact
  `-2^399 - log 2π - 400 log 2`. At the mean the scores are `520 log 2 - log 2π` at `c = 2^-520`,
  whose reciprocal determinant is `2^1040`, `540 log 2 - log 2π` at `c = 2^-540`, whose determinant
  `2^-1080` rounds to zero, and `-600 log 2 - log 2π` at `c = 2^600`, whose determinant is
  `2^1200`, within a relative `1e-15`.
  In each case the responsibility is `1` and the log-likelihood is the score. Over two features the
  VJP of the score at upstream `1`, every entry finite and exact, is `1` for the weight and, for the
  mean, the input and the covariance, `(1, 0)`, `(-1, 0)` and `diag(1/2, -2^-401)` at `2^400`, the
  rounding of the exact `diag((1 - 2^-400) / 2, -2^-401)`, and zero, zero and `-I / (2 c)` at the
  mean.
  Over one feature, at `c = 2^400`, the point `2^700` and upstream `2^300`, the score is `-2^999`,
  the rounding of `-2^999 - 200 log 2 - log 2π / 2`, and the VJP, every entry finite and exact, is
  `2^300` for the weight and `2^600`, `-2^600` and `2^899` for the mean, the input and the
  covariance, the rounding of `2^899 - 2^-101`. The upstream times the score, `-2^1299`, is out of
  range there, and the tape's quotient `(v / c) / c` is `2^-100`.
* Gradients: the tape's VJP of `GMM.scores` at an upstream `g` agrees within `1e-12` with
  PyTorch's float64 autograd through `torch.linalg.solve` and `torch.logdet`, which treat the
  entries of a covariance as independent, and within `1e-8` with central differences of
  `⟪g, scores⟫` at step `1e-6` along every entry of the weights, the means, the covariances
  (asymmetric directions included) and the input. The third derivatives are below `60`, so the
  truncation `M h² / 6` is below `1e-11`, and the rounding `ε |f| / h` is below `2e-9`. At the
  responsibilities as the upstream the VJP is PyTorch's gradient of the `logsumexp` of the scores,
  the log-likelihood, within `1e-12`.
* EM: on twenty rows from two clusters, from equal weights, means `(-1, 1)` and `(4, 0)` and
  covariances `0.5 I`, the responsibilities and the negative log-likelihood `128.57` of the start
  are scikit-learn's within `1e-12`, and one `emStep` gives scikit-learn's weights, means and
  covariances after `_e_step` and `_m_step` with `reg_covar = 1e-6` within `1e-12`: scikit-learn
  adds `10 ε` to each count, a relative change of `1e-16`. Over thirty steps the negative
  log-likelihood never rises by more than `1e-12` (scikit-learn's rises by at most `1.4e-14`, the
  rounding at the fixed point) and ends at `49.2226`, below half the start and below `50`, with the
  parameters and the likelihood within `1e-9` of scikit-learn's thirty steps. The means are within
  `0.01` of the clusters' sample means, and every row is assigned to its cluster. `emTrain` takes
  the same thirty steps.
* Branches: an empty dataset returns a valid mixture unchanged, and an invalid one as `none`, with
  a negative log-likelihood of zero; a third component at `(1000, 1000)`, whose responsibilities
  underflow to zero, keeps its mean and covariance and a positive weight, and the next step is
  valid.
* Range: in binary64 the rows `±2^511` of one feature give the variance `2^1022`, and a step to the
  variance `2^2000` returns `none`. At the means `2^60` and `1` and the rows `2^60` and `1`, in
  either order, the step keeps both means.
-/

@[expose] public section

namespace TorchLeanTest.Models.GMM

open TorchLean
open TorchLeanTest.Harness.Gradient

/-! The mixtures, the data and the values that `classical_reference.py gmm` prints. -/

section Reference

/-- Two components over two features, with correlated covariances. -/
def two : TorchLean.GMM Float 2 2 :=
  { weights := [0.4, 0.6]
    means := [[0.1, -0.2], [1.0, 0.5]]
    covariances := [[[1.0, 0.3], [0.3, 2.0]], [[0.5, -0.1], [-0.1, 0.8]]] }

/-- The observed point of `two`. -/
def twoInput : Tensor Float [2] := [0.3, -0.4]

/-- Two components over three features. -/
def three : TorchLean.GMM Float 2 3 :=
  { weights := [0.3, 0.7]
    means := [[0.2, -0.1, 0.4], [1.0, 0.5, -0.3]]
    covariances := [[[1.2, 0.3, -0.2], [0.3, 0.9, 0.1], [-0.2, 0.1, 0.7]],
      [[0.6, -0.1, 0.05], [-0.1, 0.8, 0.2], [0.05, 0.2, 1.1]]] }

/-- The observed point of `three`. -/
def threeInput : Tensor Float [3] := [0.5, -0.3, 0.2]

/-- The upstream gradient of the two log scores. -/
def upstream : Tensor Float [2] := [0.7, -1.3]

/-- The start of EM: equal weights, a mean on each side of the gap between the clusters and
covariances `0.5 I`. -/
def start : TorchLean.GMM Float 2 2 :=
  { weights := [0.5, 0.5]
    means := [[-1, 1], [4, 0]]
    covariances := [[[0.5, 0], [0, 0.5]], [[0.5, 0], [0, 0.5]]] }

/-- The sample means of the two clusters. -/
def clusterMeans : Tensor Float [2, 2] :=
  [[-0.06499999999999997, 0.04899999999999999], [2.897, 2.099]]

/-- scikit-learn's `_estimate_weighted_log_prob` of `two` at `twoInput`. -/
def twoScores : Tensor Float [2] := [-3.1154157543913037, -3.061231753579447]

/-- scikit-learn's `predict_proba`. -/
def twoResponsibilities : Tensor Float [2] := [0.48645731297286476, 0.5135426870271353]

/-- scikit-learn's `score_samples`. -/
def twoLogLikelihood : Float := -2.3948096300671047

/-- NumPy's determinants of the covariances. -/
def twoDeterminants : Tensor Float [2] := [1.91, 0.39]

/-- PyTorch's float64 gradients of `⟪upstream, scores⟫` with respect to the weights, the means, the
covariances and the input. -/
def twoGradient : TensorPack Float (TorchLean.GMM.parameterShapes 2 2 ++ [[2]]) :=
  .cons [1.7499999999999998, -2.166666666666667] <|
  .cons [[0.16858638743455495, -0.09528795811518323], [2.1666666666666665, 1.7333333333333334]] <|
  .cons [[[-0.346191168005263, 0.0434993558290617], [0.0434993558290617, -0.1767605054686001]],
      [[-0.4722222222222219, -1.2777777777777775], [-1.2777777777777777, -0.3222222222222222]]] <|
  .cons [-2.3352530541012215, -1.63804537521815] .nil

/-- PyTorch's float64 gradients of the `logsumexp` of the scores. -/
def twoLikelihoodGradient : TensorPack Float (TorchLean.GMM.parameterShapes 2 2 ++ [[2]]) :=
  .cons [1.2161432824321619, 0.855904478378559] <|
  .cons [[0.11715725862173705, -0.06621932009054704], [-0.8559044783785589, -0.6847235827028471]] <|
  .cons [[[-0.24058175051825406, 0.03022939964665125], [0.03022939964665125, -0.12283777218568653]],
      [[0.18654328374917306, 0.5047641795565859], [0.5047641795565859, 0.12728835832296514]]] <|
  .cons [0.7387472197568218, 0.750942902793394] .nil

/-- scikit-learn's `_estimate_weighted_log_prob` of `three` at `threeInput`. -/
def threeScores : Tensor Float [2] := [-3.8232992140675774, -3.752010917715274]

/-- scikit-learn's `predict_proba`. -/
def threeResponsibilities : Tensor Float [2] := [0.4821854697580059, 0.517814530241994]

/-- scikit-learn's `score_samples`. -/
def threeLogLikelihood : Float := -3.0938727671516317

/-- NumPy's determinants of the covariances. -/
def threeDeterminants : Tensor Float [2] := [0.6329999999999999, 0.489]

/-- PyTorch's float64 gradients of `⟪upstream, scores⟫`. -/
def threeGradient : TensorPack Float (TorchLean.GMM.parameterShapes 2 3 ++ [[3]]) :=
  .cons [2.3333333333333335, -1.8571428571428574] <|
  .cons [[0.21011058451816744, -0.21342812006319112, -0.10947867298578198],
      [1.4515337423312884, 1.724028629856851, -0.9703476482617588]] <|
  .cons [[[-0.311278822228711, 0.09514111942179596, -0.13254419262819794],
      [0.09514111942179593, -0.4098012423600348, 0.11621594303811683],
      [-0.13254419262819794, 0.11621594303811683, -0.5388322364726758]],
      [[0.30619895366780814, -0.8029853086930887, 0.46197322694368137],
      [-0.8029853086930885, -0.269205078182176, 0.47727039866845666],
      [0.46197322694368126, 0.4772703986684568, 0.2626003153215317]]] <|
  .cons [-1.6616443268494558, -1.51060050979366, 1.0798263212475407] .nil

/-- PyTorch's float64 gradients of the `logsumexp` of the scores. -/
def threeLikelihoodGradient : TensorPack Float (TorchLean.GMM.parameterShapes 2 3 ++ [[3]]) :=
  .cons [1.607284899193353, 0.7397350432028489] <|
  .cons [[0.14473181556717396, -0.14701705476033983, -0.07541289337447488],
      [-0.5781732791659077, -0.6867131346869801, 0.38650777819698956]] <|
  .cons [[[-0.21442017874581407, 0.06553666480243032, -0.09130126255160463],
      [0.06553666480243032, -0.28228600650683977, 0.08005377012457718],
      [-0.09130126255160463, 0.08005377012457719, -0.3711672500919059]],
      [[-0.12196482104160483, 0.31984420031702643, -0.1840126534570927],
      [0.31984420031702643, 0.1072294623828175, -0.19010580560378168],
      [-0.18401265345709272, -0.19010580560378174, -0.10459866070739882]]] <|
  .cons [0.4334414635987337, 0.8337301894473199, -0.3110948848225147] .nil

/-- Twenty rows, ten from each of two clusters at `(0, 0)` and `(3, 2)` with correlated noise,
shuffled and rounded to two decimals. -/
def data : Tensor Float [20, 2] :=
  [[3.23, 2.66], [-0.19, -0.21], [-0.51, -0.03], [3.69, 0.96], [-1.14, -0.89], [3.61, 2.67],
    [-0.12, 0.48], [1.85, 2.12], [2.28, 2.73], [3.11, 1.96], [2.77, 3.15], [2.74, 2.09],
    [2.01, 2.31], [-0.93, -0.06], [0.26, 0.47], [-0.28, -0.36], [1.11, 0.34], [1.04, 1.13],
    [3.68, 0.34], [0.11, -0.38]]

/-- The cluster of each row. -/
def clusters : Array Nat := #[1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0]

/-- scikit-learn's negative log-likelihood of `start` on the data, `-sum(score_samples)`. -/
def startNegLogLikelihood : Float := 128.5747866915792

/-- scikit-learn's `predict_proba` of `start` on the data. -/
def startResponsibilities : Tensor Float [20, 2] :=
  [[2.305985772321308e-06, 0.9999976940142274], [0.9999998107127605, 1.892872396118236e-07],
    [0.9999999946168923, 5.383107617928244e-09], [7.735738303405429e-10, 0.9999999992264264],
    [0.999999999944797, 5.5203210668354e-11], [5.2628920304088575e-08, 0.9999999473710797],
    [0.9999999041038589, 9.589614098117376e-08], [0.4353637081969709, 0.5646362918030282],
    [0.03422415769239614, 0.9657758423076045], [1.8879822571444514e-06, 0.9999981120177429],
    [0.0006108793594344018, 0.9993891206405652], [9.902887994211981e-05, 0.9999009711200579],
    [0.18542741929298262, 0.8145725807070168], [0.9999999999142855, 8.571442368714014e-11],
    [0.9999956267511158, 4.37324888446099e-06], [0.9999998961169512, 1.0388304853513553e-07],
    [0.9728802827982372, 0.02711971720176305], [0.997156862794317, 0.0028431372056829424],
    [2.474036258523812e-10, 0.9999999997525966], [0.9999946585069227, 5.3414930777042924e-06]]

/-- scikit-learn's parameters after one `_e_step` and `_m_step` from `start`. -/
def stepped : TorchLean.GMM Float 2 2 :=
  { weights := [0.5312878238649896, 0.4687121761350105]
    means := [[0.05412119583504221, 0.18111163448868153], [2.959697098289674, 2.086093862332759]]
    covariances := [[[0.6871848749545989, 0.5149260231173735],
      [0.5149260231173735, 0.5468738683363057]], [[0.38770847917642604, -0.24439754510862005],
      [-0.24439754510862005, 0.7106295825877955]]] }

/-- Their negative log-likelihood. -/
def stepNegLogLikelihood : Float := 49.91747117230455

/-- scikit-learn's parameters after thirty steps from `start`. -/
def trained : TorchLean.GMM Float 2 2 :=
  { weights := [0.5003490457251607, 0.49965095427483924]
    means := [[-0.06351202452446737, 0.050581819035388866], [2.8975791369479125, 2.098848058114094]]
    covariances := [[[0.49323001208817613, 0.28641431780523774],
      [0.28641431780523774, 0.29668165102548205]], [[0.4209812548740727, -0.24459306009651435],
      [-0.24459306009651435, 0.660506060883977]]] }

/-- Their negative log-likelihood. -/
def trainedNegLogLikelihood : Float := 49.22261840422182


end Reference

/-- The parameters of a mixture followed by an input, the arguments of `scoresProgram`. -/
def arguments {k d : Nat} (mixture : TorchLean.GMM Float k d) (x : Tensor Float [d]) :
    TensorPack Float (TorchLean.GMM.parameterShapes k d ++ [[d]]) :=
  .cons mixture.weights (.cons mixture.means (.cons mixture.covariances (.cons x .nil)))

/-- `⟪upstream, scores⟫` in the pure interpreter at a pack of arguments, which takes any
covariance, symmetric or not. -/
def objective {d : Nat} : TensorPack Float (TorchLean.GMM.parameterShapes 2 d ++ [[d]]) → Float
  | .cons weights (.cons means (.cons covariances (.cons x .nil))) =>
    let scores := Id.run (TorchLean.GMM.scores (m := Id) (α := Float) weights means covariances x)
    scores.getScalar 0 * upstream.getScalar 0 + scores.getScalar 1 * upstream.getScalar 1

/-- `Factorization.eliminate` on `GMM.entryOps` in the pure interpreter, on the rows of a matrix
each followed by the entry of `column` at that row. -/
def eliminateOnTape {n : Nat} (matrix : Tensor Float [n, n]) (column : Fin n → Float) :
    Array (Array (Tensor Float .scalar)) :=
  Id.run (Factorization.eliminate (TorchLean.GMM.entryOps (m := Id) (α := Float)) n
    (Tensor.scalar 0)
    ((List.finRange n).toArray.map fun i =>
      ((List.finRange n).toArray.map fun j => Tensor.scalar (Tensor.get2 matrix i j)).push
        (Tensor.scalar (column i))))

/-- The product of the pivots of `eliminateOnTape` on a matrix, from the first. -/
def checkForward.pivotProduct {n : Nat} (matrix : Tensor Float [n, n]) : Float :=
  let reduced := eliminateOnTape matrix fun _ => 0
  (List.range n).foldl (init := 1) fun product k =>
    product * ((reduced.getD k #[]).getD k (Tensor.scalar 0)).item

/-- The inverse of a matrix in row-major order, column `j` from `Factorization.eliminate` and
`Factorization.backSubstitute` on column `j` of the identity, on `GMM.entryOps` in the pure
interpreter. -/
def inverseOnTape {n : Nat} (matrix : Tensor Float [n, n]) : Array Float :=
  let columns := (List.finRange n).toArray.map fun j =>
    (Id.run (Factorization.backSubstitute (TorchLean.GMM.entryOps (m := Id) (α := Float)) n
      (Tensor.scalar 0) (eliminateOnTape matrix fun i => if i = j then 1 else 0))).map
        Tensor.item
  (Array.range n).flatMap fun i => columns.map fun column => column.getD i 0

/-- `Factorization.determinant` on `GMM.entryOps` in the pure interpreter, on the entries of a
matrix. -/
def determinantOnTape {n : Nat} (matrix : Tensor Float [n, n]) : Float :=
  (Id.run (Factorization.determinant (TorchLean.GMM.entryOps (m := Id) (α := Float)) n
    fun r c => Tensor.scalar (Tensor.get2 matrix r c))).item

/-- `Factorization.inverseEntries` on `GMM.entryOps` in the pure interpreter, on the entries of a
matrix and its `Tensor.det`, in row-major order. -/
def inverseEntriesOnTape {n : Nat} (matrix : Tensor Float [n, n]) : Array Float :=
  let rows := Id.run (Factorization.inverseEntries (TorchLean.GMM.entryOps (m := Id) (α := Float)) n
    (fun r c => Tensor.scalar (Tensor.get2 matrix r c)) (Tensor.det matrix))
  rows.flatMap fun row => row.map Tensor.item

/-- Throw unless `determinantOnTape` of a matrix is `Tensor.det` of it and `inverseEntriesOnTape`
is `Tensor.inv?` of it, bit for bit. -/
def checkCofactors {n : Nat} (label : String) (matrix : Tensor Float [n, n]) : IO Unit := do
  let det := (Tensor.det matrix).item
  unless (determinantOnTape matrix).toBits == det.toBits do
    throw <| IO.userError
      s!"GMM {label}: determinant on the tape {determinantOnTape matrix}, Tensor.det {det}"
  let some inverse := Tensor.inv? matrix
    | throw <| IO.userError s!"GMM {label}: Tensor.inv? rejected the matrix"
  unless (inverseEntriesOnTape matrix).map Float.toBits == inverse.toArray.map Float.toBits do
    throw <| IO.userError s!"GMM {label}: the inverse on the tape is not Tensor.inv?"

/-- Throw unless `inverseOnTape` of a matrix is `Tensor.inv?` of it within `1e-15`. -/
def checkInverse {n : Nat} (label : String) (matrix : Tensor Float [n, n]) : IO Unit := do
  let some inverse := Tensor.inv? matrix
    | throw <| IO.userError s!"GMM {label}: Tensor.inv? rejected the matrix"
  let computed := inverseOnTape matrix
  let expected := inverse.toArray
  for i in [0:expected.size] do
    Harness.assertApprox s!"GMM {label}: inverse by substitution[{i}]" computed[i]! expected[i]!
      1e-15

/-- A matrix whose inverse differs from its transpose. -/
def asymmetric : Tensor Float [3, 3] := [[2, 1, 0.5], [-0.3, 1.5, 0.7], [0.2, -0.4, 3]]

/-- The cofactor programs on `asymmetric`, on the cyclic permutation `[[0, 1, 0], [0, 0, 1],
[1, 0, 0]]`, whose first pivot is zero, with determinant `1` and its transpose as the inverse, on
the singular `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]`, with determinant `0`, and on `2^-530 I`, with
the inverse `2^530 I`, whose determinant `2^-1060` has the reciprocal `+∞`. -/
def checkCofactorPrograms : IO Unit := do
  checkCofactors "the asymmetric matrix" asymmetric
  let cyclic : Tensor Float [3, 3] := [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
  checkCofactors "the cyclic permutation" cyclic
  unless determinantOnTape cyclic == 1 &&
      inverseEntriesOnTape cyclic == #[0, 0, 1, 1, 0, 0, 0, 1, 0] do
    throw <| IO.userError s!"GMM: the cofactors of the cyclic permutation give determinant \
      {determinantOnTape cyclic} and inverse {inverseEntriesOnTape cyclic}"
  let singular : Tensor Float [3, 3] := [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
  unless determinantOnTape singular == 0 && (Tensor.det singular).item == 0 do
    throw <| IO.userError
      s!"GMM: the singular matrix has the determinant {determinantOnTape singular}"
  let small : Tensor Float [2, 2] := [[Float.scaleB 1 (-530), 0], [0, Float.scaleB 1 (-530)]]
  checkCofactors "2^-530 I" small
  unless (Tensor.det small).item == Float.scaleB 1 (-1060) &&
      (Tensor.inv? small).map Tensor.toArray ==
        some #[Float.scaleB 1 530, 0, 0, Float.scaleB 1 530] do
    throw <| IO.userError s!"GMM: the inverse of 2^-530 I is {(Tensor.inv? small).map
      Tensor.toArray}, not 2^530 I"

/-- The scores, the responsibilities and the log-likelihood of a mixture at a point are
scikit-learn's, and on its covariances the product of the pivots is NumPy's determinant,
substitution gives `Tensor.inv?` and the cofactor programs are `Tensor.det` and
`Tensor.inv?`. -/
def checkForward {d : Nat} (label : String) (mixture : TorchLean.GMM Float 2 d)
    (x : Tensor Float [d]) (scores responsibilities : Tensor Float [2]) (logLikelihood : Float)
    (determinants : Tensor Float [2]) : IO Unit := do
  let some computed := mixture.forward x
    | throw <| IO.userError s!"GMM {label}: forward rejected valid parameters"
  assertTensorApprox s!"GMM {label} scores" computed scores 1e-12
  let some posterior := mixture.responsibilities x
    | throw <| IO.userError s!"GMM {label}: responsibilities rejected valid parameters"
  assertTensorApprox s!"GMM {label} responsibilities" posterior responsibilities 1e-12
  Harness.assertApprox s!"GMM {label} responsibilities sum to one"
    (posterior.getScalar 0 + posterior.getScalar 1) 1 1e-15
  let some likelihood := mixture.logLikelihood x
    | throw <| IO.userError s!"GMM {label}: logLikelihood rejected valid parameters"
  Harness.assertApprox s!"GMM {label} log-likelihood" likelihood logLikelihood 1e-12
  for k in List.finRange 2 do
    let covariance := Tensor.unstack mixture.covariances k
    Harness.assertApprox s!"GMM {label} determinant {k}" (checkForward.pivotProduct covariance)
      (determinants.getScalar k) 1e-15
    checkInverse s!"{label}, covariance {k}" covariance
    checkCofactors s!"{label}, covariance {k}" covariance

/-- `forward` and `logLikelihood` reject an asymmetric covariance, an indefinite one, weights
summing to `0.9` and a zero weight. -/
def checkRejections : IO Unit := do
  let cases : List (String × TorchLean.GMM Float 2 2) :=
    [("an asymmetric covariance",
        { two with covariances := [[[1.0, 0.3], [0.2, 2.0]], [[0.5, -0.1], [-0.1, 0.8]]] }),
      ("an indefinite covariance",
        { two with covariances := [[[1.0, 2.0], [2.0, 1.0]], [[0.5, -0.1], [-0.1, 0.8]]] }),
      ("weights summing to 0.9", { two with weights := [0.3, 0.6] }),
      ("a zero weight", { two with weights := [0, 1] })]
  for (label, mixture) in cases do
    unless (mixture.forward twoInput).isNone && (mixture.logLikelihood twoInput).isNone do
      throw <| IO.userError s!"GMM: {label} was accepted"

/-- One component of weight `1`, mean zero and covariance `covariance`, at `x`: the score is `score`
within a relative `tol`, on the graph too, the responsibility is `1`, the log-likelihood is the
score, and the VJP of the score at `upstream` is `gradient`, every entry finite. -/
def checkScale {d : Nat} (label : String) (covariance : Tensor Float [d, d]) (x : Tensor Float [d])
    (score tol upstream : Float)
    (gradient : TensorPack Float (TorchLean.GMM.parameterShapes 1 d ++ [[d]])) : IO Unit := do
  let mixture : TorchLean.GMM Float 1 d :=
    { weights := [1], means := Tensor.zeros [1, d]
      covariances := Tensor.stackLeading fun _ => covariance }
  let some computed := mixture.forward x
    | throw <| IO.userError s!"GMM at {label}: forward rejected valid parameters"
  Harness.assertApprox s!"GMM at {label}: score" (computed.getScalar 0) score (tol * score.abs)
  let some posterior := mixture.responsibilities x
    | throw <| IO.userError s!"GMM at {label}: responsibilities rejected valid parameters"
  unless posterior.toArray == #[1] do
    throw <| IO.userError s!"GMM at {label}: responsibility {posterior.toArray}, expected 1"
  let some likelihood := mixture.logLikelihood x
    | throw <| IO.userError s!"GMM at {label}: logLikelihood rejected valid parameters"
  unless likelihood == computed.getScalar 0 do
    throw <| IO.userError s!"GMM at {label}: log-likelihood {likelihood}, score {computed.toArray}"
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.GMM.parameterShapes 1 d) (inputShapes := [[d]])
    (TorchLean.GMM.scoresProgram 1 d)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked (arguments mixture x) () [upstream])
  Harness.assertApprox s!"GMM at {label}: score on the graph" (value.getScalar 0) score
    (tol * score.abs)
  assertPackApprox s!"GMM at {label}: gradient" 0 gradients gradient 0

/-- The scores and their VJPs at covariances `2^400 I`, `2^-520 I`, `2^-540 I` and `2^600 I` over
two features at upstream `1`, and `2^400` over one at upstream `2^300`. At one feature, covariance
`2^800` and input `2^500`, and at `2^-800` and `2^-500`, the divisor pullback of `u = v / c` and, at
zero input and the covariances `[[p, b], [b, 2 b² / p]]` with `p = 2^-800`, `b = 2^-200` and with
`p = 2^800`, `b = 2^200`, of the multiplier `b / p` is in range, where PyTorch's
`-(g · ((x / y) / y))` gives `-2^-801` for `2^-601`, `+∞` for `-2^799`, `-∞` for `-2^800` and
`-2^-801` for `-2^-800`. -/
def checkScales : IO Unit := do
  let scaled (c : Float) : Tensor Float [2, 2] := [[c, 0], [0, c]]
  let large := Float.scaleB 1 400
  checkScale "covariance 2^400 I" (scaled large) [large, 0] (-Float.scaleB 1 399) 0 1 <|
    .cons [1] <| .cons [[1, 0]] <| .cons [[[0.5, 0], [0, -Float.scaleB 1 (-401)]]] <|
    .cons [-1, 0] .nil
  checkScale "covariance 2^-520 I" (scaled (Float.scaleB 1 (-520))) [0, 0]
    358.5986568247622 1e-15 1 <|
    .cons [1] <| .cons [[0, 0]] <|
    .cons [[[-Float.scaleB 1 519, 0], [0, -Float.scaleB 1 519]]] <| .cons [0, 0] .nil
  checkScale "covariance 2^-540 I" (scaled (Float.scaleB 1 (-540))) [0, 0]
    372.46160043596115 1e-15 1 <|
    .cons [1] <| .cons [[0, 0]] <|
    .cons [[[-Float.scaleB 1 539, 0], [0, -Float.scaleB 1 539]]] <| .cons [0, 0] .nil
  checkScale "covariance 2^600 I" (scaled (Float.scaleB 1 600)) [0, 0]
    (-417.72618540237653) 1e-15 1 <|
    .cons [1] <| .cons [[0, 0]] <|
    .cons [[[-Float.scaleB 1 (-601), 0], [0, -Float.scaleB 1 (-601)]]] <| .cons [0, 0] .nil
  checkScale "covariance 2^400 at 2^700" [[large]] [Float.scaleB 1 700] (-Float.scaleB 1 999) 0
    (Float.scaleB 1 300) <|
    .cons [Float.scaleB 1 300] <| .cons [[Float.scaleB 1 600]] <|
    .cons [[[Float.scaleB 1 899]]] <| .cons [-Float.scaleB 1 600] .nil
  checkScale "covariance 2^800 at 2^500" [[Float.scaleB 1 800]] [Float.scaleB 1 500]
    (-Float.scaleB 1 199) 0 1 <|
    .cons [1] <| .cons [[Float.scaleB 1 (-300)]] <| .cons [[[Float.scaleB 1 (-601)]]] <|
    .cons [-Float.scaleB 1 (-300)] .nil
  checkScale "covariance 2^-800 at 2^-500" [[Float.scaleB 1 (-800)]] [Float.scaleB 1 (-500)]
    276.3399336907735 1e-15 1 <|
    .cons [1] <| .cons [[Float.scaleB 1 300]] <| .cons [[[-Float.scaleB 1 799]]] <|
    .cons [-Float.scaleB 1 300] .nil
  checkScale "correlated covariance at p = 2^-800, b = 2^-200"
    [[Float.scaleB 1 (-800), Float.scaleB 1 (-200)], [Float.scaleB 1 (-200), Float.scaleB 1 401]]
    [0, 0] 136.79155904557973 1e-15 1 <|
    .cons [1] <| .cons [[0, 0]] <|
    .cons [[[-Float.scaleB 1 800, Float.scaleB 1 199],
      [Float.scaleB 1 199, -Float.scaleB 1 (-401)]]] <| .cons [0, 0] .nil
  checkScale "correlated covariance at p = 2^800, b = 2^200"
    [[Float.scaleB 1 800, Float.scaleB 1 200], [Float.scaleB 1 200, Float.scaleB 1 (-399)]]
    [0, 0] (-140.4673131783984) 1e-15 1 <|
    .cons [1] <| .cons [[0, 0]] <|
    .cons [[[-Float.scaleB 1 (-800), Float.scaleB 1 (-201)],
      [Float.scaleB 1 (-201), -Float.scaleB 1 399]]] <| .cons [0, 0] .nil

/-- The tape's VJP of the scores agrees with PyTorch and with central differences, and at the
responsibilities it is PyTorch's gradient of the log-likelihood. -/
def checkGradients {d : Nat} (label : String) (mixture : TorchLean.GMM Float 2 d)
    (x : Tensor Float [d]) (scores : Tensor Float [2])
    (gradient likelihoodGradient :
      TensorPack Float (TorchLean.GMM.parameterShapes 2 d ++ [[d]])) : IO Unit := do
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.GMM.parameterShapes 2 d) (inputShapes := [[d]])
    (TorchLean.GMM.scoresProgram 2 d)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked (arguments mixture x) () upstream)
  assertTensorApprox s!"GMM {label} scores on the graph" value scores 1e-12
  assertPackApprox s!"GMM {label} gradient vs PyTorch" 1e-12 gradients gradient 0
  checkPack s!"GMM {label} gradient vs central differences" 1e-6 1e-8 objective
    (arguments mixture x) gradients 0
  let some posterior := mixture.responsibilities x
    | throw <| IO.userError s!"GMM {label}: responsibilities rejected valid parameters"
  let (likelihood, _) ← IO.ofExcept (graph.vjpChecked (arguments mixture x) () posterior)
  assertPackApprox s!"GMM {label} log-likelihood gradient vs PyTorch" 1e-12 likelihood
    likelihoodGradient 0

/-- The negative log-likelihood of a mixture of two components on `rows`. -/
def negLogLikelihood {n : Nat} (mixture : TorchLean.GMM Float 2 2) (rows : Tensor Float [n, 2]) :
    IO Float := do
  let some value := mixture.batchNegLogLikelihood rows
    | throw <| IO.userError "GMM: batchNegLogLikelihood rejected valid parameters"
  pure value

/-- Throw unless the parameters of two mixtures are within `tol`. -/
def assertMixtureApprox {k d : Nat} (label : String) (a b : TorchLean.GMM Float k d)
    (tol : Float) : IO Unit := do
  assertTensorApprox s!"{label}: weights" a.weights b.weights tol
  assertTensorApprox s!"{label}: means" a.means b.means tol
  assertTensorApprox s!"{label}: covariances" a.covariances b.covariances tol

/-- One EM step is scikit-learn's, and thirty steps from `start` lower the negative log-likelihood
below half its start, reach scikit-learn's fixed point and recover the clusters. -/
def checkEM : IO Unit := do
  let some posterior := start.batchResponsibilities data
    | throw <| IO.userError "GMM: batchResponsibilities rejected the start"
  assertTensorApprox "GMM responsibilities of the start" posterior startResponsibilities 1e-12
  let initial ← negLogLikelihood start data
  Harness.assertApprox "GMM negative log-likelihood of the start" initial startNegLogLikelihood
    1e-12
  let some first := start.emStep data | throw <| IO.userError "GMM: emStep rejected the start"
  assertMixtureApprox "GMM one EM step vs scikit-learn" first stepped 1e-12
  Harness.assertApprox "GMM negative log-likelihood after one step" (← negLogLikelihood first data)
    stepNegLogLikelihood 1e-12
  let mut mixture := start
  let mut losses := #[initial]
  for i in [0:30] do
    let some next := mixture.emStep data
      | throw <| IO.userError s!"GMM: emStep {i} rejected its parameters"
    mixture := next
    losses := losses.push (← negLogLikelihood mixture data)
  for i in [0:30] do
    unless losses[i + 1]! ≤ losses[i]! + 1e-12 do
      throw <| IO.userError
        s!"GMM: EM step {i} raised the negative log-likelihood to {losses[i + 1]!}"
  let final := losses.back!
  unless final < initial / 2 && final < 50 do
    throw <| IO.userError
      s!"GMM: negative log-likelihood {final} is not below half of {initial} and 50"
  Harness.assertApprox "GMM thirty EM steps vs scikit-learn" final trainedNegLogLikelihood 1e-9
  assertMixtureApprox "GMM thirty EM steps vs scikit-learn" mixture trained 1e-9
  assertTensorApprox "GMM means vs the clusters' sample means" mixture.means clusterMeans 0.01
  let some viaTrain := TorchLean.GMM.emTrain 30 start data
    | throw <| IO.userError "GMM: emTrain rejected the start"
  assertMixtureApprox "GMM emTrain vs thirty emStep" viaTrain mixture 0
  let some posterior := mixture.batchResponsibilities data
    | throw <| IO.userError "GMM: batchResponsibilities rejected the trained mixture"
  for i in List.finRange 20 do
    let assigned := if Tensor.get2 posterior i 1 > Tensor.get2 posterior i 0 then 1 else 0
    unless assigned == clusters[i.val]! do
      throw <| IO.userError s!"GMM: row {i} assigned to component {assigned}"

/-- An empty dataset leaves a valid mixture unchanged, and a component whose responsibilities
underflow to zero keeps its mean and covariance. -/
def checkBranches : IO Unit := do
  let empty := Tensor.zeros (α := Float) [0, 2]
  let some same := start.emStep empty | throw <| IO.userError "GMM: emStep rejected no rows"
  assertMixtureApprox "GMM emStep on no rows" same start 0
  unless ({ start with weights := [0.3, 0.6] }.emStep empty).isNone do
    throw <| IO.userError "GMM: emStep on no rows accepted weights summing to 0.9"
  Harness.assertApprox "GMM negative log-likelihood of no rows" (← negLogLikelihood start empty) 0
    0
  let far : TorchLean.GMM Float 3 2 :=
    { weights := [0.4, 0.4, 0.2]
      means := [[-1, 1], [4, 0], [1000, 1000]]
      covariances := [[[0.5, 0], [0, 0.5]], [[0.5, 0], [0, 0.5]], [[1, 0], [0, 1]]] }
  let some posterior := far.batchResponsibilities data
    | throw <| IO.userError "GMM: batchResponsibilities rejected three components"
  unless (List.finRange 20).all fun i => Tensor.get2 posterior i 2 == 0 do
    throw <| IO.userError "GMM: the responsibilities of the far component did not underflow"
  let some next := far.emStep data | throw <| IO.userError "GMM: emStep rejected three components"
  unless (Tensor.unstack next.means 2).toArray == #[1000, 1000] &&
      (Tensor.unstack next.covariances 2).toArray == #[1, 0, 0, 1] &&
      next.weights.getScalar 2 > 0 do
    throw <| IO.userError s!"GMM: the far component moved: {next.means.toArray}"
  Harness.assertApprox "GMM weights after a step with an empty component"
    (next.weights.toArray.foldl (· + ·) 0) 1 1e-15
  unless (next.emStep data).isSome do
    throw <| IO.userError "GMM: the step after an empty component was rejected"

/-- In binary64, one component of weight `1`, mean `0` and variance `1` on the rows `2^511`,
`-2^511`, `2^511` and `-2^511` has the responsibility `1` at every row, so the step gives the mean
`0` and the variance `2^1022`, the exact `2^1022 + 10^-6` rounded, where the sum of the squares
overflows. At the variance `2^1000` the rows `±2^1000` have finite scores but the variance `2^2000`
is beyond the range, and the step returns `none`. -/
def checkScaledCovariance : IO Unit := do
  let big := Float.scaleB 1 511
  let unit : TorchLean.GMM Float 1 1 := { weights := [1], means := [[0]], covariances := [[[1]]] }
  let rows : Tensor Float [4, 1] := [[big], [-big], [big], [-big]]
  let some next := unit.emStep rows
    | throw <| IO.userError "GMM: emStep rejected the rows ±2^511"
  unless next.means.toArray == #[0] && next.covariances.toArray == #[Float.scaleB 1 1022] do
    throw <| IO.userError s!"GMM: the rows ±2^511 give the mean {next.means.toArray} and the \
      variance {next.covariances.toArray}, not 0 and 2^1022"
  let huge := Float.scaleB 1 1000
  let wide : TorchLean.GMM Float 1 1 :=
    { weights := [1], means := [[0]], covariances := [[[huge]]] }
  let rows : Tensor Float [2, 1] := [[huge], [-huge]]
  unless (wide.batchResponsibilities rows).isSome && (wide.emStep rows).isNone do
    throw <| IO.userError "GMM: the step to the variance 2^2000 was not refused"

/-- In binary64, at the means `2^60` and `1`, unit variances and the rows `2^60` and `1`, in either
order, each row has responsibility `1` for its own component and `0` for the other, so the step
keeps the means `2^60` and `1` and gives each component the variance `10^-6`. The first row as the
reference of both means gives the second `2^60 + (1 - 2^60)`, which rounds to `0`. -/
def checkSeparatedMeans : IO Unit := do
  let big := Float.scaleB 1 60
  let apart : TorchLean.GMM Float 2 1 :=
    { weights := [0.5, 0.5], means := [[big], [1]], covariances := [[[1]], [[1]]] }
  let jitter := Algebraic.defaultEpsilon (α := Float)
  for (label, rows) in [("2^60 first", ([[big], [1]] : Tensor Float [2, 1])),
      ("1 first", [[1], [big]])] do
    let some next := apart.emStep rows
      | throw <| IO.userError s!"GMM: emStep rejected the rows 2^60 and 1, {label}"
    unless next.means.toArray == #[big, 1] && next.covariances.toArray == #[jitter, jitter] do
      throw <| IO.userError s!"GMM: the rows 2^60 and 1, {label}, give the means \
        {next.means.toArray} and the variances {next.covariances.toArray}, not 2^60 and 1"

/-- Run every check. -/
def run : IO Unit := do
  checkForward "two features" two twoInput twoScores twoResponsibilities twoLogLikelihood
    twoDeterminants
  checkForward "three features" three threeInput threeScores threeResponsibilities
    threeLogLikelihood threeDeterminants
  checkInverse "the asymmetric matrix" asymmetric
  checkInverse "a negative pivot" ([[-1]] : Tensor Float [1, 1])
  checkInverse "an indefinite matrix" ([[1, 2], [2, 1]] : Tensor Float [2, 2])
  checkCofactorPrograms
  checkRejections
  checkScales
  checkGradients "two features" two twoInput twoScores twoGradient twoLikelihoodGradient
  checkGradients "three features" three threeInput threeScores threeGradient
    threeLikelihoodGradient
  checkEM
  checkBranches
  checkScaledCovariance
  checkSeparatedMeans
  IO.println "gmm: scikit-learn scores, likelihoods and EM, tape gradients: ok"

/-- The binary64 matrix `2^-530 I`. -/
def smallIdentity : Tensor FloatLib.Floats.Binary64 [2, 2] :=
  Tensor.ofArray (#[0x1ed0000000000000, 0, 0, 0x1ed0000000000000].map
    FloatLib.Floats.ExecFloat.Binary.ofNatBits) (by simp [Shape.size])

/-- The bit patterns, extracted by `word`, of `Tensor.det a`, of the entries of `Tensor.inv? a` and
of those of `Factorization.inverseEntries` on `GMM.entryOps` at `Tensor.det a`, for a `2 × 2` matrix
`a`. It is neither inlined nor specialized, so the binary64 check below calls the generic code
instead of compiling a copy of the operator table's rules for binary64, a copy whose compilation
exceeds the compiler's heartbeat limit. -/
@[noinline, nospecialize]
def inverseWords {α : Type} [Storage α] [Context α] (word : α → Nat) (a : Tensor α [2, 2]) :
    Nat × Option (Array Nat) × Array Nat :=
  let program := Id.run (Factorization.inverseEntries (TorchLean.GMM.entryOps (m := Id) (α := α)) 2
    (fun r c => Tensor.scalar (Tensor.get2 a r c)) (Tensor.det a))
  (word (Tensor.det a).item, (Tensor.inv? a).map fun t => (Tensor.toArray t).map word,
    program.flatMap (·.map fun t => word t.item))

-- At binary64 the determinant of `2^-530 I` is `2^-1060`, whose reciprocal is `+∞`, and both
-- `Tensor.inv?` and `Factorization.inverseEntries` on `GMM.entryOps` give `2^530 I`, with `-0`
-- off the diagonal (the cofactor `-0` over the determinant).
#guard
  inverseWords FloatLib.Floats.ExecFloat.Binary.toNatBits smallIdentity ==
    (0x4000, some #[0x6110000000000000, 0x8000000000000000, 0x8000000000000000,
      0x6110000000000000],
      #[0x6110000000000000, 0x8000000000000000, 0x8000000000000000, 0x6110000000000000])

end TorchLeanTest.Models.GMM
