import Verso
import VersoManual
import VersoBlueprint
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLean.NN.Models.Autoencoder
import TorchLean.NN.Models.GAN
import TorchLean.NN.Models.GMM
import TorchLean.NN.Models.GCN
import TorchLean.NN.Models.HMM
import TorchLean.NN.Models.KNN
import TorchLean.NN.Models.LinearRegression
import TorchLean.NN.Models.LogisticRegression
import TorchLean.NN.Models.NaiveBayes
import TorchLean.NN.Models.PCA
import TorchLean.NN.Models.RandomForest
import TorchLean.NN.Models.SVM
import TorchLean.NN.Models.Transformer
import TorchLean.NN.Models.VAE
import TorchLean.NN.Models.VQVAE
import TorchLean.NN.UniversalApproximation
import TorchLean.NN.Models.Diffusion.ForwardProcess.Gaussian
import TorchLean.NN.Models.Hopfield.Convergence
import TorchLean.NN.Models.Hopfield.Dynamics
import TorchLean.NN.RL.MDP.Bellman
import TorchLean.NN.RL.PolicyGradient.Real
import TorchLean.NN.Attention.CausalMask
import TorchLean.NN.StateSpace.Causality
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre
open Verso.Genre.Manual
open Informal

/-! Theorem index: the model API, the example models and the mathematical model families. -/

#doc (Manual) "Models and Mathematical Examples" =>

This part covers the seeded model builders, reference definitions for several model families, and
mathematical results about them: universal approximation by two-layer ReLU networks, Gaussianity
of the forward diffusion kernel, convergence of asynchronous Hopfield networks, contraction of the
Bellman optimality operator, exact forms of the policy KL divergence, causal masking in attention,
and causality of diagonal state-space recurrences. Each result is stated about the library's own
model definitions, not about a separate paper formulation.

:::group "model_api"
Seeded construction of executable models.
:::

:::definition "seeded_builder_state" (parent := "model_api") (lean := "TorchLean.nn.Builder")
`nn.Builder` is the state monad that seeded builders run in: it threads a `SeedStream` through a
pure construction and gives the same result whenever `nn.build` starts from the same seed.
:::

:::definition "seeded_relu_mlp" (parent := "model_api") (lean := "TorchLean.nn.mlp")
This {uses "seeded_builder_state"}[seeded builder] constructs an MLP with configured hidden widths,
activation, optional dropout, and batch shape. Each hidden stage runs a linear layer followed by
the activation and optional dropout, and a final linear layer produces the output.
:::

:::group "model_specs"
Reference definitions used by the mathematical examples below.
:::

:::definition "knn_model_container" (parent := "model_specs") (lean := "TorchLean.KNN")
A k-nearest-neighbor model stores $`k` together with an array of
{uses "shape_indexed_tensors"}[fixed-length feature vectors] and their labels or regression
targets. The structure asserts no statistical property.
:::

:::definition "hopfield_asynchronous_update" (parent := "model_specs") (lean := "TorchLean.Hopfield.updateAt")
A Hopfield state is a Boolean vector. Given weights $`W` and thresholds $`\theta`, `updateAt p s u`
sets coordinate `u` to `true` exactly when $`\theta_u` is at most the net input of `u`, so ties go
to the active state.
:::

:::definition "hopfield_energy" (parent := "model_specs") (lean := "TorchLean.Hopfield.energy")
Hopfield energy is

$$`E(s) = -\tfrac12 \sum_{i,j} W_{ij}\,x_i x_j + \sum_i \theta_i x_i,`

where $`x \in \{-1,1\}^n` is the $`\pm1` encoding of the Boolean state $`s`, computed by left
folds at any scalar with the needed operations.
:::

:::group "model_theorems"
Representative mathematical results attached to model semantics.
:::

:::theorem "real_relu_universal_approximation" (parent := "model_theorems") (lean := "TorchLean.UniversalApproximation.relu_Icc")
`UniversalApproximation.relu_Icc`: let $`a<b`, $`L>0`, and let $`f:\mathbb{R}\to\mathbb{R}` be
$`L`-Lipschitz on $`[a,b]`. Then for every $`\varepsilon>0` there are a hidden width and linear
layers `l1 : Linear ℝ 1 hidDim`, `l2 : Linear ℝ hidDim 1` such that
$`|f(x) - \mathtt{mlpEval}\ l_1\ l_2\ x| < \varepsilon` for every $`x \in [a,b]`. The network is
evaluated with the real instance of {uses "scalar_context"}[the scalar context].
:::

:::proof "real_relu_universal_approximation"
A uniform grid gives a piecewise-linear interpolant whose slope changes become shifted ReLU hinges,
and the {uses "shape_indexed_tensors"}[shape-indexed tensor semantics] show that the constructed
two-layer MLP computes the hinge sum exactly. Each hidden unit encodes one change of slope, so the
width grows with the grid needed for the tolerance. The proof constructs the parameters; it says
nothing about whether training finds them.
:::

:::definition "forward_diffusion_kernel" (parent := "model_theorems") (lean := "TorchLean.Diffusion.forwardKernel")
`forwardKernel a b` is the Markov kernel that sends $`x` to the law of $`a x + b Z`, where $`Z` is
a standard Gaussian on the state space: a forward diffusion step scales the current value and adds
independent Gaussian noise.
:::

:::theorem "forward_noising_is_gaussian" (parent := "model_theorems") (lean := "TorchLean.Diffusion.isGaussian_forwardKernel")
`Diffusion.isGaussian_forwardKernel`: on a finite-dimensional real inner-product space with its
Borel structure, for all $`a`, $`b` and $`x`, the measure `forwardKernel a b x` of the
{uses "forward_diffusion_kernel"}[forward diffusion kernel] is Gaussian.
:::

:::proof "forward_noising_is_gaussian"
For fixed $`x`, the {uses "forward_diffusion_kernel"}[forward kernel] is the image of a standard
Gaussian under the affine map $`z \mapsto a x + b z`, and affine images of Gaussian measures are
Gaussian. The result describes the forward corruption process; it says nothing about the law
produced by a learned reverse denoiser.
:::

:::theorem "hopfield_cycle_progress" (parent := "model_theorems") (lean := "TorchLean.Hopfield.cycleUpdate_progress")
`Hopfield.cycleUpdate_progress`: if $`W` is symmetric with zero diagonal and a full sweep of
{uses "hopfield_asynchronous_update"}[asynchronous coordinate updates] changes the state $`s`, then
either the sweep strictly lowers {uses "hopfield_energy"}[the energy], or it leaves the energy
unchanged and strictly increases the number of active coordinates.
:::

:::proof "hopfield_cycle_progress"
We fold the one-coordinate {uses "hopfield_energy"}[energy] inequalities over
{uses "hopfield_asynchronous_update"}[the updates] of one sweep. When the state changes without
lowering the energy, the tie rule forces the active-coordinate count to increase. Energy alone
doesn't suffice, because a unit exactly at its threshold can flip without changing the energy.
:::

:::theorem "hopfield_has_no_nontrivial_cycles" (parent := "model_theorems") (lean := "TorchLean.Hopfield.cycleUpdate_eq_self_of_cycle")
`Hopfield.cycleUpdate_eq_self_of_cycle`: under the same symmetry and zero-diagonal hypotheses, if
$`k>0` sweeps return a state to itself, then one sweep already fixes it. With
{uses "hopfield_cycle_progress"}[cycle progress], the sweep has no periodic orbit other than fixed
points.
:::

:::proof "hopfield_has_no_nontrivial_cycles"
Energy never increases along a sweep, so it is constant on a cycle. By
{uses "hopfield_cycle_progress"}[cycle progress], a first sweep that changed the state would then
strictly increase the active-coordinate count, which never decreases afterwards and yet must
return to its starting value.
:::

:::definition "bellman_value_distance" (parent := "model_theorems") (lean := "TorchLean.RL.MDP.valueSupDist")
For two real value functions, the distance is the supremum of their pointwise absolute differences.
:::

:::theorem "bellman_optimality_contraction" (parent := "model_theorems") (lean := "TorchLean.RL.MDP.bellmanMax_contraction")
`RL.MDP.bellmanMax_contraction`: for an MDP with a finite nonempty action space, a discount
$`\gamma \ge 0` and a lawful transition law, and for bounded measurable value functions
$`v_1, v_2`,

$$`d(T^\ast v_1, T^\ast v_2) \le \gamma\, d(v_1, v_2),`

where $`T^\ast` is the Bellman optimality operator and $`d` is
{uses "bellman_value_distance"}[the sup distance]; for $`\gamma<1`, $`T^\ast` is a contraction.
The transition law may be a successor function, a probability row or a measure. Lawfulness
(`LawfulTransition`) is Blackwell's conditions: the expected next value is monotone, is zero at the
zero function, and shifts by $`c` when the values shift by a constant $`c`.
:::

:::proof "bellman_optimality_contraction"
After unfolding {uses "bellman_value_distance"}[the sup distance], the maximum over actions is
nonexpansive. Two value functions within $`d` of each other lie within the constant shifts by
$`\pm d`, so monotonicity and the shift law keep their expected next values within $`d`, and the
discount scales that difference by $`\gamma`.
:::

:::theorem "bellman_fixed_point_unique" (parent := "model_theorems") (lean := "TorchLean.RL.MDP.bellmanMax_fixedPoint_unique")
`RL.MDP.bellmanMax_fixedPoint_unique`: for a valid MDP (lawful transitions, $`0 \le \gamma < 1`,
measurable rewards, terminal flags and expected next values) with a finite nonempty action space,
any two bounded measurable fixed points $`v`, $`w` of the Bellman optimality operator are equal.
The proof uses {uses "bellman_optimality_contraction"}[the contraction bound].
:::

:::proof "bellman_fixed_point_unique"
Applying {uses "bellman_optimality_contraction"}[the Bellman contraction] to two fixed points gives
$`d\le\gamma d`; since $`d\ge0` and $`\gamma<1`, the sup distance is zero, which forces pointwise
equality. Boundedness makes the distance finite. The theorem gives uniqueness only. For bounded
rewards, `RL.MDP.bellmanMax_existsUnique_fixedPoint` also gives existence.
:::

:::definition "policy_kl_tilted" (parent := "model_theorems") (lean := "TorchLean.RL.PolicyGradient.klTilted")
For log-weights $`l` with weights $`p=e^{l}` and a shift $`\delta=a-b`, the policy KL uses the
form of Section 4.1 of [Amos (2026)](https://arxiv.org/abs/2611.18511), centered at the largest
shift instead of the mean: with $`c_i=\delta_i-\max_j\delta_j` and
$`t_i=c_i-\log\sum_j p_j e^{c_j}`, it sums $`p_i(e^{t_i}-1-t_i)`. From $`t_i=-2` to $`t_i=1` a
term is a weight times $`\operatorname{expm1x}t_i`, which FloatLib rounds once and never makes
negative. Above that range the term is $`e^{t_i+l_i}-p_i-p_i t_i`, and below it the same with
$`p_i t_i` computed as four times $`p_i t_i/4`. Since every $`c_i\le0`, no $`e^{c_i}` overflows.
The form computes $`c/4` from a quarter of $`a` and of $`b`, each centered at its largest entry, so
$`c/4` is finite when $`c` is not. The value doesn't depend on the centering.
:::

:::theorem "policy_kl_tilted_exact" (parent := "model_theorems") (lean := "TorchLean.RL.PolicyGradient.klTilted_eq_log_sum_exp")
`RL.PolicyGradient.klTilted_eq_log_sum_exp`: over the reals, for log-weights $`l` with
$`\sum_i e^{l_i} = 1`, {uses "policy_kl_tilted"}[the tilted form] equals
$`\log\sum_i p_i e^{\delta_i}-\sum_i p_i\delta_i`, where $`p_i=e^{l_i}`. This is
$`\operatorname{KL}(p\,\|\,q)` for $`q_i\propto p_i e^{\delta_i}`.
:::

:::theorem "policy_kl_from_logits" (parent := "model_theorems") (lean := "TorchLean.RL.PolicyGradient.klFromLogits_eq_sum")
`RL.PolicyGradient.klFromLogits_eq_sum`: over the reals, for all logit vectors, `klFromLogits`,
{uses "policy_kl_tilted"}[the tilted form] of the old policy's log-softmax and the shift from the
old logits to the new, equals $`\sum_i p_i(\log p_i-\log q_i)`, where $`p` and $`q` are the
softmaxes of the old and new logits. Nothing is clamped.
:::

:::theorem "policy_kl_from_probabilities" (parent := "model_theorems") (lean := "TorchLean.RL.PolicyGradient.kl_eq_sum")
`RL.PolicyGradient.kl_eq_sum`: over the reals, for $`0<\epsilon<1` and any two vectors (they need
not be probability vectors), `kl oldProbs newProbs ε`, computed with
{uses "policy_kl_tilted"}[the tilted form] of the old vector and the log-ratios, equals
$`\sum_i p_i(\log p_i-\log q_i)`, where $`p` and $`q` are the guarded vectors: each entry $`x` is
replaced by $`\min(\max(x,\epsilon),1-\epsilon)` and each vector is divided by its sum.
:::

:::theorem "causal_mask_blocks_future" (parent := "model_theorems") (lean := "TorchLean.Attention.get2_causalMask_eq_false_of_lt")
`Attention.get2_causalMask_eq_false_of_lt`: for a query index $`i`, a key index $`j` and a diagonal
offset with $`i + \mathit{diagonal} < j`, the entry $`(i,j)` of the
{uses "shape_indexed_tensors"}[typed mask] `causalMask nQ nK diagonal` is `false`. At offset `0`
these are the strict-future keys.
:::

:::proof "causal_mask_blocks_future"
We read the {uses "shape_indexed_tensors"}[typed mask] at the two indices, and the result follows
from the comparison that defines that entry.
:::

:::theorem "masked_attention_future_zero" (parent := "model_theorems") (lean := "TorchLean.Softmax.innermost_causalMask_eq_zero")
`Softmax.innermost_causalMask_eq_zero`: over the reals, for every score matrix of shape
$`[n_Q, n_K]` and indices with $`i + \mathit{diagonal} < j`, row softmax under the causal mask
gives query $`i` zero weight on key $`j`. The proof uses
{uses "causal_mask_blocks_future"}[the causal-mask result].
:::

:::proof "masked_attention_future_zero"
By the {uses "causal_mask_blocks_future"}[causal-mask theorem] the key is blocked, so its numerator
is zero, and so is its weight, whether or not the row has an allowed key. Rows are queries and
columns are keys. Zero weights exclude the future values from this attention mixture; causality of
a whole model also depends on its other operations.
:::

:::theorem "mamba_prefix_causality" (parent := "model_theorems") (lean := "TorchLean.Dynamics.DiagonalSSM.projectedRun_causal")
`Dynamics.DiagonalSSM.projectedRun_causal`: at every scalar with `Storage`, `Add`, `Mul` and
`Zero`, for a diagonal state-space model with input and output projections over
{uses "shape_indexed_tensors"}[shape-indexed tensors], an optional gate, an initial state and input
sequences `xs` and `ys`, the first `xs.size` outputs of the run on `xs ++ ys` are the outputs of the
run on `xs`. This covers the ungated `S4` runs and the compact `Mamba.DiagonalBlock`, gated by
`sigmoid(gateProj x)`.
:::

:::proof "mamba_prefix_causality"
The generic array-scan prefix lemma `scanArray_append_outputs_take` shows that appending inputs
leaves every earlier step and state unchanged. Both runs start from the same initial state, so the
comparison isolates the appended inputs. Chunked or parallel scans in a runtime, native kernels and
reordered floating-point arithmetic are outside the statement.
:::
