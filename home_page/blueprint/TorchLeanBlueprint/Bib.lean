import VersoManual
import VersoBlueprint

/-!
Bibliography entries for the TorchLean guide.

Register papers once with `@[bib "label"]` and cite them with `{Informal.citet label}[]` or
`{Informal.citep label}[]`. The rendered bibliography links back to the citing sections.

Verso's `Citable` type covers papers: conference proceedings, journal articles, arXiv preprints,
and theses. Books and living web resources (standards pages, project repositories, framework
documentation) have no faithful `Citable` shape, so those stay as ordinary links in the prose that
discusses them rather than being forced into a paper-shaped record here.
-/

open Verso.Genre.Manual.Bibliography

namespace TorchLeanBlueprint.Bib

/-! ## TorchLean and the proof assistant it is written in -/

/-- The TorchLean paper. The same entry appears in `README.md` as BibTeX. -/
@[bib "torchlean2026"]
def torchlean2026 : Citable := .arXiv
  { title := inlines!"TorchLean: Formalizing Neural Networks in Lean"
    authors := #[inlines!"Robert Joseph George", inlines!"Jennifer Cruden",
      inlines!"Will Adkisson", inlines!"Xiangru Zhong", inlines!"Huan Zhang",
      inlines!"Anima Anandkumar"]
    year := 2026
    id := "2602.22631" }

/-- The language paper for Lean 4, which is both the proof assistant and the host language. -/
@[bib "lean4"]
def lean4 : Citable := .inProceedings
  { title := inlines!"The Lean 4 Theorem Prover and Programming Language"
    authors := #[inlines!"Leonardo de Moura", inlines!"Sebastian Ullrich"]
    year := 2021
    booktitle := inlines!"Automated Deduction (CADE 28)"
    url := some "https://lean-lang.org/papers/lean4.pdf" }

/-- Mathlib, which supplies the real analysis, measure theory, and algebra the proofs build on. -/
@[bib "mathlib2020"]
def mathlib2020 : Citable := .inProceedings
  { title := inlines!"The Lean Mathematical Library"
    authors := #[inlines!"The mathlib Community"]
    year := 2020
    booktitle := inlines!"Certified Programs and Proofs (CPP)"
    url := some "https://doi.org/10.1145/3372885.3373824" }

/-- Reference-counting optimization and in-place updates of uniquely owned values in Lean. -/
@[bib "immutablebeans2019"]
def immutablebeans2019 : Citable := .inProceedings
  { title := inlines!"Counting Immutable Beans: Reference Counting Optimized for Purely " ++
      inlines!"Functional Programming"
    authors := #[inlines!"Sebastian Ullrich", inlines!"Leonardo de Moura"]
    year := 2019
    booktitle := inlines!"Implementation and Application of Functional Languages (IFL)"
    url := some "https://arxiv.org/abs/1908.05647" }

/-! ## Deep learning frameworks and automatic differentiation -/

/-- PyTorch, the framework whose surface syntax and idioms TorchLean deliberately echoes. -/
@[bib "pytorch2019"]
def pytorch2019 : Citable := .arXiv
  { title := inlines!"PyTorch: An Imperative Style, High-Performance Deep Learning Library"
    authors := #[inlines!"Adam Paszke", inlines!"Sam Gross", inlines!"Francisco Massa",
      inlines!"Adam Lerer", inlines!"James Bradbury", inlines!"Gregory Chanan",
      inlines!"Trevor Killeen", inlines!"Zeming Lin", inlines!"Natalia Gimelshein",
      inlines!"Luca Antiga", inlines!"Alban Desmaison", inlines!"Andreas Köpf",
      inlines!"Edward Yang", inlines!"Zachary DeVito", inlines!"Martin Raison",
      inlines!"Alykhan Tejani", inlines!"Sasank Chilamkurthy", inlines!"Benoit Steiner",
      inlines!"Lu Fang", inlines!"Junjie Bai", inlines!"Soumith Chintala"]
    year := 2019
    id := "1912.01703" }

/-- PyTorch FX program capture and transformation, compared with TorchLean's IR in the guide. -/
@[bib "fx2022"]
def fx2022 : Citable := .inProceedings
  { title := inlines!"torch.fx: Practical Program Capture and Transformation for Deep Learning " ++
      inlines!"in Python"
    authors := #[inlines!"James K. Reed", inlines!"Zachary DeVito", inlines!"Horace He",
      inlines!"Ansley Ussery", inlines!"Jason Ansel"]
    year := 2022
    booktitle := inlines!"Machine Learning and Systems (MLSys)"
    url := some "https://arxiv.org/abs/2112.08429" }

/--
A reference for operations represented as data with declared types and a verifier. The IR chapter
compares this approach with TorchLean's smaller node array and explicit shape checker.
-/
@[bib "mlir2021"]
def mlir2021 : Citable := .inProceedings
  { title := inlines!"MLIR: Scaling Compiler Infrastructure for Domain Specific Computation"
    authors := #[inlines!"Chris Lattner", inlines!"Mehdi Amini", inlines!"Uday Bondhugula",
      inlines!"Albert Cohen", inlines!"Andy Davis", inlines!"Jacques Pienaar",
      inlines!"River Riddle", inlines!"Tatiana Shpeisman", inlines!"Nicolas Vasilache",
      inlines!"Oleksandr Zinenko"]
    year := 2021
    booktitle := inlines!"Code Generation and Optimization (CGO)"
    url := some "https://doi.org/10.1109/CGO51591.2021.9370308" }

/-- The survey that fixes the vocabulary of forward mode, reverse mode, and the tape. -/
@[bib "baydin2018"]
def baydin2018 : Citable := .article
  { title := inlines!"Automatic Differentiation in Machine Learning: a Survey"
    authors := #[inlines!"Atılım Güneş Baydin", inlines!"Barak A. Pearlmutter",
      inlines!"Alexey Andreyevich Radul", inlines!"Jeffrey Mark Siskind"]
    journal := inlines!"Journal of Machine Learning Research"
    year := 2018
    month := none
    volume := inlines!"18"
    number := inlines!"153"
    pages := some (1, 43)
    url := some "https://jmlr.org/papers/v18/17-468.html" }

/-- Reverse-mode differentiation as a transformation of functional programs. -/
@[bib "pearlmutter2008"]
def pearlmutter2008 : Citable := .article
  { title := inlines!"Reverse-Mode AD in a Functional Framework: Lambda the Ultimate Backpropagator"
    authors := #[inlines!"Barak A. Pearlmutter", inlines!"Jeffrey Mark Siskind"]
    journal := inlines!"ACM Transactions on Programming Languages and Systems"
    year := 2008
    month := none
    volume := inlines!"30"
    number := inlines!"2"
    pages := none
    url := some "https://doi.org/10.1145/1330017.1330018" }

/-- Checkpoint schedules that trade reverse-mode storage for recomputation. -/
@[bib "griewank2000"]
def griewank2000 : Citable := .article
  { title := inlines!"Algorithm 799: Revolve. An Implementation of Checkpointing for " ++
      inlines!"the Reverse or Adjoint Mode of Computational Differentiation"
    authors := #[inlines!"Andreas Griewank", inlines!"Andrea Walther"]
    journal := inlines!"ACM Transactions on Mathematical Software"
    year := 2000
    month := none
    volume := inlines!"26"
    number := inlines!"1"
    pages := some (19, 45)
    url := some "https://doi.org/10.1145/347837.347846" }

/--
A reference for conservative fields in nonsmooth automatic differentiation. The guide uses it
when explaining why a rule at a kink requires a stated convention and an appropriate mathematical
notion of derivative.
-/
@[bib "bolte2020"]
def bolte2020 : Citable := .inProceedings
  { title := inlines!"A Mathematical Model for Automatic Differentiation in Machine Learning"
    authors := #[inlines!"Jérôme Bolte", inlines!"Edouard Pauwels"]
    year := 2020
    booktitle := inlines!"Neural Information Processing Systems (NeurIPS)"
    url := some "https://arxiv.org/abs/2006.02080" }

/-- High-level tracing and function transformations for machine-learning programs. -/
@[bib "jax2018"]
def jax2018 : Citable := .inProceedings
  { title := inlines!"Compiling Machine Learning Programs via High-Level Tracing"
    authors := #[inlines!"Roy Frostig", inlines!"Matthew James Johnson",
      inlines!"Chris Leary"]
    year := 2018
    booktitle := inlines!"Systems for Machine Learning (SysML)"
    url := some "https://mlsys.org/Conferences/doc/2018/146.pdf" }

/-- FlashAttention, the reference point for a fused attention kernel with an exact specification. -/
@[bib "flashattention2022"]
def flashattention2022 : Citable := .arXiv
  { title := inlines!"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
    authors := #[inlines!"Tri Dao", inlines!"Daniel Y. Fu", inlines!"Stefano Ermon",
      inlines!"Atri Rudra", inlines!"Christopher Ré"]
    year := 2022
    id := "2205.14135" }

/-! ## Floating-point arithmetic and its formalizations -/

/-- Flocq, whose separation of formats from rounding operators shaped TorchLean's float layer. -/
@[bib "flocq2011"]
def flocq2011 : Citable := .inProceedings
  { title := inlines!"Flocq: A Unified Library for Proving Floating-Point Algorithms in Coq"
    authors := #[inlines!"Sylvie Boldo", inlines!"Guillaume Melquiond"]
    year := 2011
    booktitle := inlines!"20th IEEE Symposium on Computer Arithmetic (ARITH)"
    url := some "https://doi.org/10.1109/ARITH.2011.40" }

/-- Goldberg's survey of floating-point arithmetic and numerical error. -/
@[bib "goldberg1991"]
def goldberg1991 : Citable := .article
  { title := inlines!"What Every Computer Scientist Should Know About Floating-Point Arithmetic"
    authors := #[inlines!"David Goldberg"]
    journal := inlines!"ACM Computing Surveys"
    year := 1991
    month := none
    volume := inlines!"23"
    number := inlines!"1"
    pages := some (5, 48)
    url := some "https://doi.org/10.1145/103162.103163" }

/-- Verified compilation of floating-point computations in CompCert. -/
@[bib "boldo2015"]
def boldo2015 : Citable := .article
  { title := inlines!"Verified Compilation of Floating-Point Computations"
    authors := #[inlines!"Sylvie Boldo", inlines!"Jacques-Henri Jourdan",
      inlines!"Xavier Leroy", inlines!"Guillaume Melquiond"]
    journal := inlines!"Journal of Automated Reasoning"
    year := 2015
    month := none
    volume := inlines!"54"
    number := inlines!"2"
    pages := some (135, 163)
    url := some "https://doi.org/10.1007/s10817-014-9317-x" }

/-! ## Robustness verification and bound propagation -/

/-- The paper that made adversarial examples a standard reason to want verified bounds. -/
@[bib "szegedy2014"]
def szegedy2014 : Citable := .arXiv
  { title := inlines!"Intriguing Properties of Neural Networks"
    authors := #[inlines!"Christian Szegedy", inlines!"Wojciech Zaremba",
      inlines!"Ilya Sutskever", inlines!"Joan Bruna", inlines!"Dumitru Erhan",
      inlines!"Ian Goodfellow", inlines!"Rob Fergus"]
    year := 2014
    id := "1312.6199" }

/-- The convex outer adversarial polytope, the dual view of a linear relaxation. -/
@[bib "wongkolter2018"]
def wongkolter2018 : Citable := .arXiv
  { title :=
      inlines!"Provable Defenses against Adversarial Examples via the \
        Convex Outer Adversarial Polytope"
    authors := #[inlines!"Eric Wong", inlines!"J. Zico Kolter"]
    year := 2018
    id := "1711.00851" }

/-- Interval bound propagation, used in TorchLean's interval enclosure proofs. -/
@[bib "gowal2018"]
def gowal2018 : Citable := .arXiv
  { title :=
      inlines!"On the Effectiveness of Interval Bound Propagation for Training \
        Verifiably Robust Models"
    authors := #[inlines!"Sven Gowal", inlines!"Krishnamurthy Dvijotham",
      inlines!"Robert Stanforth", inlines!"Rudy Bunel", inlines!"Chongli Qin",
      inlines!"Jonathan Uesato", inlines!"Relja Arandjelovic",
      inlines!"Timothy Mann", inlines!"Pushmeet Kohli"]
    year := 2018
    id := "1810.12715" }

/-- CROWN, the linear relaxation TorchLean's affine bound propagation follows. -/
@[bib "crown2018"]
def crown2018 : Citable := .arXiv
  { title :=
      inlines!"Efficient Neural Network Robustness Certification with General Activation Functions"
    authors := #[inlines!"Huan Zhang", inlines!"Tsui-Wei Weng", inlines!"Pin-Yu Chen",
      inlines!"Cho-Jui Hsieh", inlines!"Luca Daniel"]
    year := 2018
    id := "1811.00866" }

/-- auto_LiRPA, which generalizes bound propagation from layer stacks to general graphs. -/
@[bib "autolirpa2020"]
def autolirpa2020 : Citable := .arXiv
  { title := inlines!"Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond"
    authors := #[inlines!"Kaidi Xu", inlines!"Zhouxing Shi", inlines!"Huan Zhang",
      inlines!"Yihan Wang", inlines!"Kai-Wei Chang", inlines!"Minlie Huang",
      inlines!"Bhavya Kailkhura", inlines!"Xue Lin", inlines!"Cho-Jui Hsieh"]
    year := 2020
    id := "2002.12920" }

/-- Beta-CROWN, the branch-and-bound method behind the alpha-beta-CROWN toolchain. -/
@[bib "betacrown2021"]
def betacrown2021 : Citable := .arXiv
  { title :=
      inlines!"Beta-CROWN: Efficient Bound Propagation with Per-neuron Split \
        Constraints for Complete and Incomplete Neural Network Robustness \
        Verification"
    authors := #[inlines!"Shiqi Wang", inlines!"Huan Zhang", inlines!"Kaidi Xu",
      inlines!"Xue Lin", inlines!"Suman Jana", inlines!"Cho-Jui Hsieh",
      inlines!"J. Zico Kolter"]
    year := 2021
    id := "2103.06624" }

/--
Branch and bound as the search strategy whose leaves an exported certificate records. Cited where
the leaf-artifact format is described, since the format only makes sense against this search.
-/
@[bib "bunel2020"]
def bunel2020 : Citable := .arXiv
  { title := inlines!"Branch and Bound for Piecewise Linear Neural Network Verification"
    authors := #[inlines!"Rudy Bunel", inlines!"Jingyue Lu", inlines!"Ilker Turkaslan",
      inlines!"Philip H. S. Torr", inlines!"Pushmeet Kohli",
      inlines!"M. Pawan Kumar"]
    year := 2019
    id := "1909.06588" }

/--
The paper that made "which arithmetic is the theorem about" more than a stylistic question: verified
networks attacked through the floating-point error their verifiers ignored.
-/
@[bib "jiarinard2020"]
def jiarinard2020 : Citable := .arXiv
  { title := inlines!"Exploiting Verified Neural Networks via Floating Point Numerical Error"
    authors := #[inlines!"Kai Jia", inlines!"Martin Rinard"]
    year := 2020
    id := "2003.03021" }

/-- Neural Lyapunov control, the learn-a-certificate loop the two-stage runners follow. -/
@[bib "neurallyapunov2019"]
def neurallyapunov2019 : Citable := .inProceedings
  { title := inlines!"Neural Lyapunov Control"
    authors := #[inlines!"Ya-Chien Chang", inlines!"Nima Roohi", inlines!"Sicun Gao"]
    year := 2019
    booktitle := inlines!"Neural Information Processing Systems (NeurIPS)"
    url := some "https://arxiv.org/abs/2005.00611" }

/-! ## Proof-carrying artifacts and testing of tensor frameworks -/

/-- Proof-carrying code, a reference for independently checkable evidence accompanying code. -/
@[bib "necula1997"]
def necula1997 : Citable := .inProceedings
  { title := inlines!"Proof-Carrying Code"
    authors := #[inlines!"George C. Necula"]
    year := 1997
    booktitle := inlines!"Principles of Programming Languages (POPL)"
    url := some "https://doi.org/10.1145/263699.263712" }

/-- TensorFuzz, coverage-guided fuzzing for neural networks. -/
@[bib "tensorfuzz2019"]
def tensorfuzz2019 : Citable := .inProceedings
  { title := inlines!"TensorFuzz: Debugging Neural Networks with Coverage-Guided Fuzzing"
    authors := #[inlines!"Augustus Odena", inlines!"Catherine Olsson",
      inlines!"David G. Andersen", inlines!"Ian Goodfellow"]
    year := 2019
    booktitle := inlines!"International Conference on Machine Learning (ICML)"
    url := some "https://proceedings.mlr.press/v97/odena19a.html" }

/-- NNSmith, which finds deep-learning compiler bugs by generating well-typed graphs. -/
@[bib "nnsmith2023"]
def nnsmith2023 : Citable := .inProceedings
  { title :=
      inlines!"NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers"
    authors := #[inlines!"Jiawei Liu", inlines!"Jinkun Lin", inlines!"Fabian Ruffy",
      inlines!"Cheng Tan", inlines!"Jinyang Li", inlines!"Aurojit Panda",
      inlines!"Lingming Zhang"]
    year := 2023
    booktitle := inlines!"Architectural Support for Programming Languages and Operating " ++
      inlines!"Systems (ASPLOS)"
    url := some "https://doi.org/10.1145/3575693.3575707" }

/-! ## Language semantics and generated proof certificates -/

/-- Matching logic, the logic underlying the K framework's language definitions. -/
@[bib "matchinglogic2017"]
def matchinglogic2017 : Citable := .article
  { title := inlines!"Matching Logic"
    authors := #[inlines!"Grigore Roșu"]
    journal := inlines!"Logical Methods in Computer Science"
    year := 2017
    month := none
    volume := inlines!"13"
    number := inlines!"4"
    pages := none
    url := some "https://doi.org/10.23638/LMCS-13(4:28)2017" }

/-- The K framework, one executable semantics reused as interpreter and as verifier. -/
@[bib "kframework2010"]
def kframework2010 : Citable := .article
  { title := inlines!"An Overview of the K Semantic Framework"
    authors := #[inlines!"Grigore Roșu", inlines!"Traian Florin Șerbănuță"]
    journal := inlines!"Journal of Logic and Algebraic Programming"
    year := 2010
    month := none
    volume := inlines!"79"
    number := inlines!"6"
    pages := some (397, 434)
    url := some "https://doi.org/10.1016/j.jlap.2010.03.012" }

/-- Proof generation for a semantics-based language framework, checkable outside the tool. -/
@[bib "kproofgen2021"]
def kproofgen2021 : Citable := .inProceedings
  { title :=
      inlines!"Towards a Trustworthy Semantics-Based Language Framework via Proof Generation"
    authors := #[inlines!"Xiaohong Chen", inlines!"Zhengyao Lin",
      inlines!"Minh-Thai Trinh", inlines!"Grigore Roșu"]
    year := 2021
    booktitle := inlines!"Computer Aided Verification (CAV)"
    url := some "https://doi.org/10.1007/978-3-030-81688-9_38" }

/-! ## Typed syntax with several interpretations -/

/-- Typed tagless-final representations with several interpreters. -/
@[bib "kiselyov2012"]
def kiselyov2012 : Citable := .inProceedings
  { title := inlines!"Typed Tagless Final Interpreters"
    authors := #[inlines!"Oleg Kiselyov"]
    year := 2012
    booktitle := inlines!"Generic and Indexed Programming (Spring School)"
    url := some "https://okmij.org/ftp/tagless-final/" }

/-! ## Optimization and learning theory -/

/--
Stochastic approximation, cited in the training chapter to explain updates formed from sampled
information.
-/
@[bib "robbins1951"]
def robbins1951 : Citable := .article
  { title := inlines!"A Stochastic Approximation Method"
    authors := #[inlines!"Herbert Robbins", inlines!"Sutton Monro"]
    journal := inlines!"The Annals of Mathematical Statistics"
    year := 1951
    month := none
    volume := inlines!"22"
    number := inlines!"3"
    pages := some (400, 407)
    url := some "https://doi.org/10.1214/aoms/1177729586" }

/--
Adam. The training chapter states the moment recurrences and the bias correction exactly as this
paper defines them, because TorchLean's checkpoint story only makes sense once you can see that the
step counter is part of the update.
-/
@[bib "adam2015"]
def adam2015 : Citable := .inProceedings
  { title := inlines!"Adam: A Method for Stochastic Optimization"
    authors := #[inlines!"Diederik P. Kingma", inlines!"Jimmy Ba"]
    year := 2015
    booktitle := inlines!"International Conference on Learning Representations (ICLR)"
    url := some "https://arxiv.org/abs/1412.6980" }

/-- Cosine annealing, the shape of the decay half of TorchLean's `warmupCosine` schedule. -/
@[bib "sgdr2017"]
def sgdr2017 : Citable := .arXiv
  { title := inlines!"SGDR: Stochastic Gradient Descent with Warm Restarts"
    authors := #[inlines!"Ilya Loshchilov", inlines!"Frank Hutter"]
    year := 2017
    id := "1608.03983" }

/--
Learning-rate warm-up. The ramp in `warmupCosine` is the recipe this paper made standard for
large-batch training.
-/
@[bib "goyal2017"]
def goyal2017 : Citable := .arXiv
  { title := inlines!"Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour"
    authors := #[inlines!"Priya Goyal", inlines!"Piotr Dollár", inlines!"Ross Girshick",
      inlines!"Pieter Noordhuis", inlines!"Lukasz Wesolowski", inlines!"Aapo Kyrola",
      inlines!"Andrew Tulloch", inlines!"Yangqing Jia", inlines!"Kaiming He"]
    year := 2017
    id := "1706.02677" }

/--
Xavier (Glorot) uniform initialization, the default TorchLean gives an affine layer. The bound
$\sqrt{6/(n_{in}+n_{out})}$ that the training chapter checks against a printed weight matrix is
this paper's.
-/
@[bib "glorot2010"]
def glorot2010 : Citable := .inProceedings
  { title := inlines!"Understanding the Difficulty of Training Deep Feedforward Neural Networks"
    authors := #[inlines!"Xavier Glorot", inlines!"Yoshua Bengio"]
    year := 2010
    booktitle := inlines!"Artificial Intelligence and Statistics (AISTATS)"
    url := some "https://proceedings.mlr.press/v9/glorot10a.html" }

/--
Kaiming initialization, which is what PyTorch's `Linear` uses by default. We cite it beside
`glorot2010` so the training chapter can explain why the same architecture and seed give two
different initial losses in the two frameworks.
-/
@[bib "he2015"]
def he2015 : Citable := .inProceedings
  { title := inlines!"Delving Deep into Rectifiers: Surpassing Human-Level Performance on " ++
      inlines!"ImageNet Classification"
    authors := #[inlines!"Kaiming He", inlines!"Xiangyu Zhang", inlines!"Shaoqing Ren",
      inlines!"Jian Sun"]
    year := 2015
    booktitle := inlines!"International Conference on Computer Vision (ICCV)"
    url := some "https://doi.org/10.1109/ICCV.2015.123" }

/-- Decoupled weight decay, the difference between Adam and AdamW that the optimizer proofs see. -/
@[bib "adamw2019"]
def adamw2019 : Citable := .arXiv
  { title := inlines!"Decoupled Weight Decay Regularization"
    authors := #[inlines!"Ilya Loshchilov", inlines!"Frank Hutter"]
    year := 2019
    id := "1711.05101" }

/-- The definition of differential privacy that the mechanism statements instantiate. -/
@[bib "dwork2006"]
def dwork2006 : Citable := .inProceedings
  { title := inlines!"Calibrating Noise to Sensitivity in Private Data Analysis"
    authors := #[inlines!"Cynthia Dwork", inlines!"Frank McSherry", inlines!"Kobbi Nissim",
      inlines!"Adam Smith"]
    year := 2006
    booktitle := inlines!"Theory of Cryptography (TCC)"
    url := some "https://doi.org/10.1007/11681878_14" }

/-- Uniform stability, the generalization route the stability predicates follow. -/
@[bib "bousquet2002"]
def bousquet2002 : Citable := .article
  { title := inlines!"Stability and Generalization"
    authors := #[inlines!"Olivier Bousquet", inlines!"André Elisseeff"]
    journal := inlines!"Journal of Machine Learning Research"
    year := 2002
    month := none
    volume := inlines!"2"
    number := inlines!""
    pages := some (499, 526)
    url := some "https://jmlr.org/papers/v2/bousquet02a.html" }

/-- Momentum, the second state variable that turns a gradient step into a two-line recurrence. -/
@[bib "polyak1964"]
def polyak1964 : Citable := .article
  { title := inlines!"Some Methods of Speeding Up the Convergence of Iteration Methods"
    authors := #[inlines!"Boris T. Polyak"]
    journal := inlines!"USSR Computational Mathematics and Mathematical Physics"
    year := 1964
    month := none
    volume := inlines!"4"
    number := inlines!"5"
    pages := some (1, 17)
    url := some "https://doi.org/10.1016/0041-5553(64)90137-5" }

/--
Dropout, our standard example of a layer that denotes two different functions. The inverted scaling
by `1 / (1 - p)` that TorchLean and PyTorch both use comes from this paper's section 10.
-/
@[bib "dropout2014"]
def dropout2014 : Citable := .article
  { title := inlines!"Dropout: A Simple Way to Prevent Neural Networks from Overfitting"
    authors := #[inlines!"Nitish Srivastava", inlines!"Geoffrey Hinton",
      inlines!"Alex Krizhevsky", inlines!"Ilya Sutskever", inlines!"Ruslan Salakhutdinov"]
    journal := inlines!"Journal of Machine Learning Research"
    year := 2014
    month := none
    volume := inlines!"15"
    number := inlines!"56"
    pages := some (1929, 1958)
    url := some "https://jmlr.org/papers/v15/srivastava14a.html" }

/--
Batch normalization, the other layer whose behavior depends on the mode, and the reason a layer
needs somewhere to put running statistics.
-/
@[bib "batchnorm2015"]
def batchnorm2015 : Citable := .arXiv
  { title := inlines!"Batch Normalization: Accelerating Deep Network Training by Reducing " ++
      inlines!"Internal Covariate Shift"
    authors := #[inlines!"Sergey Ioffe", inlines!"Christian Szegedy"]
    year := 2015
    id := "1502.03167" }

/-! ## Universal approximation -/

/--
Cybenko's density theorem for continuous functions on a finite-dimensional unit cube and continuous
sigmoidal activations. TorchLean's hinge construction instead supplies a width bound for univariate
Lipschitz functions using ReLU. Their different hypotheses matter when comparing these results.
-/
@[bib "cybenko1989"]
def cybenko1989 : Citable := .article
  { title := inlines!"Approximation by Superpositions of a Sigmoidal Function"
    authors := #[inlines!"George Cybenko"]
    journal := inlines!"Mathematics of Control, Signals and Systems"
    year := 1989
    month := none
    volume := inlines!"2"
    number := inlines!"4"
    pages := some (303, 314)
    url := some "https://doi.org/10.1007/BF02551274" }

/--
Hornik's multilayer version, which removes the sigmoid-specific hypothesis. Cited alongside
Cybenko because the two together are what "universal approximation" normally means in the
literature, and neither of them is the finite-precision statement TorchLean needs.
-/
@[bib "hornik1991"]
def hornik1991 : Citable := .article
  { title := inlines!"Approximation Capabilities of Multilayer Feedforward Networks"
    authors := #[inlines!"Kurt Hornik"]
    journal := inlines!"Neural Networks"
    year := 1991
    month := none
    volume := inlines!"4"
    number := inlines!"2"
    pages := some (251, 257)
    url := some "https://doi.org/10.1016/0893-6080(91)90009-T" }

/-! ## Architectures used by the worked examples -/

/-- Residual learning, the skip connection the ResNet example builds. -/
@[bib "resnet2016"]
def resnet2016 : Citable := .arXiv
  { title := inlines!"Deep Residual Learning for Image Recognition"
    authors := #[inlines!"Kaiming He", inlines!"Xiangyu Zhang", inlines!"Shaoqing Ren",
      inlines!"Jian Sun"]
    year := 2016
    id := "1512.03385" }

/-- The transformer, whose attention block the causal-mask proofs are about. -/
@[bib "transformer2017"]
def transformer2017 : Citable := .arXiv
  { title := inlines!"Attention Is All You Need"
    authors := #[inlines!"Ashish Vaswani", inlines!"Noam Shazeer", inlines!"Niki Parmar",
      inlines!"Jakob Uszkoreit", inlines!"Llion Jones", inlines!"Aidan N. Gomez",
      inlines!"Łukasz Kaiser", inlines!"Illia Polosukhin"]
    year := 2017
    id := "1706.03762" }

/--
Byte-pair encoding, the merge rule that the GPT-2 vocabulary and merge files spell out. We cite it
in the data chapter because a tokenizer is a semantic dependency of a text dataset, not a parsing
detail.
-/
@[bib "sennrich2016"]
def sennrich2016 : Citable := .inProceedings
  { title := inlines!"Neural Machine Translation of Rare Words with Subword Units"
    authors := #[inlines!"Rico Sennrich", inlines!"Barry Haddow", inlines!"Alexandra Birch"]
    year := 2016
    booktitle := inlines!"Association for Computational Linguistics (ACL)"
    url := some "https://aclanthology.org/P16-1162/" }

/-- The vision transformer, the patch-token layout in the image examples. -/
@[bib "vit2021"]
def vit2021 : Citable := .arXiv
  { title :=
      inlines!"An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale"
    authors := #[inlines!"Alexey Dosovitskiy", inlines!"Lucas Beyer",
      inlines!"Alexander Kolesnikov", inlines!"Dirk Weissenborn", inlines!"Xiaohua Zhai",
      inlines!"Thomas Unterthiner", inlines!"Mostafa Dehghani", inlines!"Matthias Minderer",
      inlines!"Georg Heigold", inlines!"Sylvain Gelly", inlines!"Jakob Uszkoreit",
      inlines!"Neil Houlsby"]
    year := 2021
    id := "2010.11929" }

/-- LoRA, the source of the low-rank adapter contract in the model chapter. -/
@[bib "lora2022"]
def lora2022 : Citable := .arXiv
  { title := inlines!"LoRA: Low-Rank Adaptation of Large Language Models"
    authors := #[inlines!"Edward J. Hu", inlines!"Yelong Shen", inlines!"Phillip Wallis",
      inlines!"Zeyuan Allen-Zhu", inlines!"Yuanzhi Li", inlines!"Shean Wang",
      inlines!"Lu Wang", inlines!"Weizhu Chen"]
    year := 2022
    id := "2106.09685" }

/--
Hopfield's original paper, cited for the energy argument the `TorchLean.Hopfield` development
formalizes. The update rule there is asynchronous and the weights are symmetric with zero diagonal,
the setting of the hypotheses `(Matrix.of p.W).IsSymm` and `(Matrix.of p.W).diag = 0`.
-/
@[bib "hopfield1982"]
def hopfield1982 : Citable := .article
  { title := inlines!"Neural Networks and Physical Systems with Emergent Collective " ++
      inlines!"Computational Abilities"
    authors := #[inlines!"John J. Hopfield"]
    journal := inlines!"Proceedings of the National Academy of Sciences"
    year := 1982
    month := none
    volume := inlines!"79"
    number := inlines!"8"
    pages := some (2554, 2558)
    url := some "https://doi.org/10.1073/pnas.79.8.2554" }

/--
The modern continuous-state Hopfield layer. Cited where the guide says our discrete energy theorem
does not transfer: that layer stores exponentially many patterns and updates all coordinates at
once, so it needs a different energy and a different convergence argument.
-/
@[bib "modernhopfield2021"]
def modernhopfield2021 : Citable := .inProceedings
  { title := inlines!"Hopfield Networks is All You Need"
    authors := #[inlines!"Hubert Ramsauer", inlines!"Bernhard Schäfl",
      inlines!"Johannes Lehner", inlines!"Philipp Seidl", inlines!"Michael Widrich",
      inlines!"Thomas Adler", inlines!"Lukas Gruber", inlines!"Markus Holzleitner",
      inlines!"Milena Pavlović", inlines!"Geir Kjetil Sandve",
      inlines!"Victor Greiff", inlines!"David Kreil", inlines!"Michael Kopp",
      inlines!"Günter Klambauer", inlines!"Johannes Brandstetter",
      inlines!"Sepp Hochreiter"]
    year := 2021
    booktitle := inlines!"International Conference on Learning Representations (ICLR)"
    url := some "https://arxiv.org/abs/2008.02217" }

/-- Structured state spaces (S4), the recurrence `S4` is the diagonal case of. -/
@[bib "s4_2022"]
def s4_2022 : Citable := .inProceedings
  { title := inlines!"Efficiently Modeling Long Sequences with Structured State Spaces"
    authors := #[inlines!"Albert Gu", inlines!"Karan Goel", inlines!"Christopher Ré"]
    year := 2022
    booktitle := inlines!"International Conference on Learning Representations (ICLR)"
    url := some "https://arxiv.org/abs/2111.00396" }

/-- Mamba, the selective state-space model behind the causality proof. -/
@[bib "mamba2024"]
def mamba2024 : Citable := .arXiv
  { title := inlines!"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
    authors := #[inlines!"Albert Gu", inlines!"Tri Dao"]
    year := 2024
    id := "2312.00752" }

/-- The Fourier neural operator, the scientific-ML example with a spectral layer. -/
@[bib "fno2021"]
def fno2021 : Citable := .arXiv
  { title :=
      inlines!"Fourier Neural Operator for Parametric Partial Differential Equations"
    authors := #[inlines!"Zongyi Li", inlines!"Nikola Kovachki",
      inlines!"Kamyar Azizzadenesheli", inlines!"Burigede Liu",
      inlines!"Kaushik Bhattacharya", inlines!"Andrew Stuart", inlines!"Anima Anandkumar"]
    year := 2021
    id := "2010.08895" }

/-- DeepONet, the operator network of branch and trunk features. -/
@[bib "deeponet2021"]
def deeponet2021 : Citable := .arXiv
  { title :=
      inlines!"Learning nonlinear operators via DeepONet based on the universal approximation \
        theorem of operators"
    authors := #[inlines!"Lu Lu", inlines!"Pengzhan Jin", inlines!"Guofei Pang",
      inlines!"Zhongqiang Zhang", inlines!"George Em Karniadakis"]
    year := 2021
    id := "1910.03193" }

/-- Physics-informed neural networks, the source of the residual objective. -/
@[bib "pinn2019"]
def pinn2019 : Citable := .article
  { title :=
      inlines!"Physics-informed neural networks: A deep learning framework for \
        solving forward and inverse problems involving nonlinear partial \
        differential equations"
    authors := #[inlines!"Maziar Raissi", inlines!"Paris Perdikaris",
      inlines!"George Em Karniadakis"]
    journal := inlines!"Journal of Computational Physics"
    year := 2019
    month := none
    volume := inlines!"378"
    number := inlines!""
    pages := some (686, 707)
    url := some "https://doi.org/10.1016/j.jcp.2018.10.045" }

/-! ## Generative models -/

/-- Denoising diffusion probabilistic models, the forward process the proofs formalize. -/
@[bib "ddpm2020"]
def ddpm2020 : Citable := .arXiv
  { title := inlines!"Denoising Diffusion Probabilistic Models"
    authors := #[inlines!"Jonathan Ho", inlines!"Ajay Jain", inlines!"Pieter Abbeel"]
    year := 2020
    id := "2006.11239" }

/-- Denoising diffusion implicit models, the deterministic sampler variant. -/
@[bib "ddim2021"]
def ddim2021 : Citable := .arXiv
  { title := inlines!"Denoising Diffusion Implicit Models"
    authors := #[inlines!"Jiaming Song", inlines!"Chenlin Meng", inlines!"Stefano Ermon"]
    year := 2021
    id := "2010.02502" }

/-- The variational autoencoder and its reparameterized objective. -/
@[bib "vae2014"]
def vae2014 : Citable := .arXiv
  { title := inlines!"Auto-Encoding Variational Bayes"
    authors := #[inlines!"Diederik P. Kingma", inlines!"Max Welling"]
    year := 2014
    id := "1312.6114" }

/-- Vector-quantized representation learning, the discrete-codebook example. -/
@[bib "vqvae2017"]
def vqvae2017 : Citable := .arXiv
  { title := inlines!"Neural Discrete Representation Learning"
    authors := #[inlines!"Aäron van den Oord", inlines!"Oriol Vinyals",
      inlines!"Koray Kavukcuoglu"]
    year := 2017
    id := "1711.00937" }

/-- Least-squares GAN, the adversarial objective used in the generative chapter. -/
@[bib "lsgan2017"]
def lsgan2017 : Citable := .arXiv
  { title := inlines!"Least Squares Generative Adversarial Networks"
    authors := #[inlines!"Xudong Mao", inlines!"Qing Li", inlines!"Haoran Xie",
      inlines!"Raymond Y. K. Lau", inlines!"Zhen Wang", inlines!"Stephen Paul Smolley"]
    year := 2017
    id := "1611.04076" }

/-- Masked autoencoders, one of the self-supervised objectives with a shape statement. -/
@[bib "mae2022"]
def mae2022 : Citable := .arXiv
  { title := inlines!"Masked Autoencoders Are Scalable Vision Learners"
    authors := #[inlines!"Kaiming He", inlines!"Xinlei Chen", inlines!"Saining Xie",
      inlines!"Yanghao Li", inlines!"Piotr Dollár", inlines!"Ross Girshick"]
    year := 2022
    id := "2111.06377" }

/-- I-JEPA, the joint-embedding predictive objective the latent-target contract is modelled on. -/
@[bib "ijepa2023"]
def ijepa2023 : Citable := .arXiv
  { title :=
      inlines!"Self-Supervised Learning from Images with a Joint-Embedding \
        Predictive Architecture"
    authors := #[inlines!"Mahmoud Assran", inlines!"Quentin Duval", inlines!"Ishan Misra",
      inlines!"Piotr Bojanowski", inlines!"Pascal Vincent", inlines!"Michael Rabbat",
      inlines!"Yann LeCun", inlines!"Nicolas Ballas"]
    year := 2023
    id := "2301.08243" }

/-! ## Reinforcement learning -/

/-- Deep Q-networks, the value-based baseline in the reinforcement-learning chapter. -/
@[bib "dqn2015"]
def dqn2015 : Citable := .article
  { title := inlines!"Human-level control through deep reinforcement learning"
    authors := #[inlines!"Volodymyr Mnih", inlines!"Koray Kavukcuoglu",
      inlines!"David Silver", inlines!"Andrei A. Rusu", inlines!"Joel Veness",
      inlines!"Marc G. Bellemare", inlines!"Alex Graves", inlines!"Martin Riedmiller",
      inlines!"Andreas K. Fidjeland", inlines!"Georg Ostrovski", inlines!"Stig Petersen",
      inlines!"Charles Beattie", inlines!"Amir Sadik", inlines!"Ioannis Antonoglou",
      inlines!"Helen King", inlines!"Dharshan Kumaran", inlines!"Daan Wierstra",
      inlines!"Shane Legg", inlines!"Demis Hassabis"]
    journal := inlines!"Nature"
    year := 2015
    month := none
    volume := inlines!"518"
    number := inlines!"7540"
    pages := some (529, 533)
    url := some "https://doi.org/10.1038/nature14236" }

/-- Generalized advantage estimation, the advantage recursion the rollout code implements. -/
@[bib "gae2015"]
def gae2015 : Citable := .arXiv
  { title :=
      inlines!"High-Dimensional Continuous Control Using Generalized Advantage Estimation"
    authors := #[inlines!"John Schulman", inlines!"Philipp Moritz", inlines!"Sergey Levine",
      inlines!"Michael I. Jordan", inlines!"Pieter Abbeel"]
    year := 2015
    id := "1506.02438" }

/-- Proximal policy optimization, the clipped surrogate objective. -/
@[bib "ppo2017"]
def ppo2017 : Citable := .arXiv
  { title := inlines!"Proximal Policy Optimization Algorithms"
    authors := #[inlines!"John Schulman", inlines!"Filip Wolski",
      inlines!"Prafulla Dhariwal", inlines!"Alec Radford", inlines!"Oleg Klimov"]
    year := 2017
    id := "1707.06347" }

/-- Blackwell's monotonicity and discounting conditions, which `RL.MDP.LawfulTransition` states for
the transition law. -/
@[bib "blackwell1965"]
def blackwell1965 : Citable := .article
  { title := inlines!"Discounted Dynamic Programming"
    authors := #[inlines!"David Blackwell"]
    journal := inlines!"The Annals of Mathematical Statistics"
    year := 1965
    month := none
    volume := inlines!"36"
    number := inlines!"1"
    pages := some (226, 235)
    url := some "https://doi.org/10.1214/aoms/1177700285" }

/-! ## ML compilers and verified compilation -/

/-- TVM, an end-to-end optimizing compiler for deep learning. -/
@[bib "tvm2018"]
def tvm2018 : Citable := .inProceedings
  { title := inlines!"TVM: An Automated End-to-End Optimizing Compiler for Deep Learning"
    authors := #[inlines!"Tianqi Chen", inlines!"Thierry Moreau", inlines!"Ziheng Jiang",
      inlines!"Lianmin Zheng", inlines!"Eddie Yan", inlines!"Haichen Shen", inlines!"Meghan Cowan",
      inlines!"Leyuan Wang", inlines!"Yuwei Hu", inlines!"Luis Ceze", inlines!"Carlos Guestrin",
      inlines!"Arvind Krishnamurthy"]
    year := 2018
    booktitle := inlines!"Operating Systems Design and Implementation (OSDI)"
    url := some "https://www.usenix.org/conference/osdi18/presentation/chen" }

/-- PyTorch 2: graph capture with TorchDynamo and compilation with TorchInductor. -/
@[bib "pytorch2024"]
def pytorch2024 : Citable := .inProceedings
  { title :=
      inlines!"PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode " ++
      inlines!"Transformation and Graph Compilation"
    authors := #[inlines!"Jason Ansel", inlines!"Edward Yang", inlines!"Horace He",
      inlines!"Natalia Gimelshein", inlines!"Animesh Jain", inlines!"Michael Voznesensky",
      inlines!"Bin Bao", inlines!"Peter Bell", inlines!"David Berard", inlines!"Evgeni Burovski",
      inlines!"Geeta Chauhan", inlines!"Anjali Chourdia", inlines!"Will Constable",
      inlines!"Alban Desmaison", inlines!"Zachary DeVito", inlines!"Elias Ellison",
      inlines!"Will Feng", inlines!"Jiong Gong", inlines!"Michael Gschwind", inlines!"Brian Hirsh",
      inlines!"Sherlock Huang", inlines!"Kshiteej Kalambarkar", inlines!"Laurent Kirsch",
      inlines!"Michael Lazos", inlines!"Mario Lezcano", inlines!"Yanbo Liang",
      inlines!"Jason Liang", inlines!"Yinghai Lu", inlines!"C. K. Luk", inlines!"Bert Maher",
      inlines!"Yunjie Pan", inlines!"Christian Puhrsch", inlines!"Matthias Reso",
      inlines!"Mark Saroufim", inlines!"Marcos Yukio Siraichi", inlines!"Helen Suk",
      inlines!"Shunting Zhang", inlines!"Michael Suo", inlines!"Phil Tillet", inlines!"Xu Zhao",
      inlines!"Eikan Wang", inlines!"Keren Zhou", inlines!"Richard Zou", inlines!"Xiaodong Wang",
      inlines!"Ajit Mathews", inlines!"William Wen", inlines!"Gregory Chanan", inlines!"Peng Wu",
      inlines!"Soumith Chintala"]
    year := 2024
    booktitle :=
      inlines!"Architectural Support for Programming Languages and Operating Systems (ASPLOS)"
    url := some "https://doi.org/10.1145/3620665.3640366" }

/-- Triton, a language and compiler for tiled GPU kernels. -/
@[bib "triton2019"]
def triton2019 : Citable := .inProceedings
  { title :=
      inlines!"Triton: An Intermediate Language and Compiler for Tiled Neural Network " ++
      inlines!"Computations"
    authors := #[inlines!"Philippe Tillet", inlines!"H. T. Kung", inlines!"David Cox"]
    year := 2019
    booktitle := inlines!"Machine Learning and Programming Languages (MAPL)"
    url := some "https://doi.org/10.1145/3315508.3329973" }

/-- CompCert, a C compiler with a machine-checked proof of semantic preservation. -/
@[bib "compcert2009"]
def compcert2009 : Citable := .article
  { title := inlines!"Formal Verification of a Realistic Compiler"
    authors := #[inlines!"Xavier Leroy"]
    journal := inlines!"Communications of the ACM"
    year := 2009
    month := none
    volume := inlines!"52"
    number := inlines!"7"
    pages := some (107, 115)
    url := some "https://doi.org/10.1145/1538788.1538814" }

/-- CakeML, a verified implementation of ML. -/
@[bib "cakeml2014"]
def cakeml2014 : Citable := .inProceedings
  { title := inlines!"CakeML: A Verified Implementation of ML"
    authors := #[inlines!"Ramana Kumar", inlines!"Magnus O. Myreen", inlines!"Michael Norrish",
      inlines!"Scott Owens"]
    year := 2014
    booktitle := inlines!"Principles of Programming Languages (POPL)"
    url := some "https://doi.org/10.1145/2535838.2535841" }

/-- Vellvm, a formal semantics of the LLVM IR for verified program transformations. -/
@[bib "vellvm2012"]
def vellvm2012 : Citable := .inProceedings
  { title :=
      inlines!"Formalizing the LLVM Intermediate Representation for Verified Program " ++
      inlines!"Transformations"
    authors := #[inlines!"Jianzhou Zhao", inlines!"Santosh Nagarakatte",
      inlines!"Milo M. K. Martin", inlines!"Steve Zdancewic"]
    year := 2012
    booktitle := inlines!"Principles of Programming Languages (POPL)"
    url := some "https://doi.org/10.1145/2103656.2103709" }

/-- Translation validation: checking each run of a compiler instead of the compiler. -/
@[bib "pnueli1998"]
def pnueli1998 : Citable := .inProceedings
  { title := inlines!"Translation Validation"
    authors := #[inlines!"Amir Pnueli", inlines!"Michael Siegel", inlines!"Eli Singerman"]
    year := 1998
    booktitle := inlines!"Tools and Algorithms for the Construction and Analysis of Systems (TACAS)"
    url := some "https://doi.org/10.1007/BFb0054170" }

/-- Alive, automatic correctness proofs of LLVM peephole optimizations. -/
@[bib "alive2015"]
def alive2015 : Citable := .inProceedings
  { title := inlines!"Provably Correct Peephole Optimizations with Alive"
    authors := #[inlines!"Nuno P. Lopes", inlines!"David Menendez", inlines!"Santosh Nagarakatte",
      inlines!"John Regehr"]
    year := 2015
    booktitle := inlines!"Programming Language Design and Implementation (PLDI)"
    url := some "https://doi.org/10.1145/2737924.2737965" }

/-! ## Tensor and array languages -/

/-- ATL, a tensor language in Coq whose scheduling rewrites are verified. -/
@[bib "atl2022"]
def atl2022 : Citable := .article
  { title := inlines!"Verified Tensor-Program Optimization Via High-Level Scheduling Rewrites"
    authors := #[inlines!"Amanda Liu", inlines!"Gilbert Louis Bernstein", inlines!"Adam Chlipala",
      inlines!"Jonathan Ragan-Kelley"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2022
    month := none
    volume := inlines!"6"
    number := inlines!"POPL"
    pages := some (1, 28)
    url := some "https://doi.org/10.1145/3498717" }

/-- Halide, which separates an image-processing algorithm from its schedule. -/
@[bib "halide2013"]
def halide2013 : Citable := .inProceedings
  { title :=
      inlines!"Halide: A Language and Compiler for Optimizing Parallelism, Locality, and " ++
      inlines!"Recomputation in Image Processing Pipelines"
    authors := #[inlines!"Jonathan Ragan-Kelley", inlines!"Connelly Barnes", inlines!"Andrew Adams",
      inlines!"Sylvain Paris", inlines!"Frédo Durand", inlines!"Saman Amarasinghe"]
    year := 2013
    booktitle := inlines!"Programming Language Design and Implementation (PLDI)"
    url := some "https://doi.org/10.1145/2491956.2462176" }

/-- TACO, a compiler for sparse and dense tensor algebra expressions. -/
@[bib "taco2017"]
def taco2017 : Citable := .article
  { title := inlines!"The Tensor Algebra Compiler"
    authors := #[inlines!"Fredrik Kjolstad", inlines!"Shoaib Kamil", inlines!"Stephen Chou",
      inlines!"David Lugato", inlines!"Saman Amarasinghe"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2017
    month := none
    volume := inlines!"1"
    number := inlines!"OOPSLA"
    pages := some (1, 29)
    url := some "https://doi.org/10.1145/3133901" }

/-- Dex, an array language with typed index sets and parallelism-preserving autodiff. -/
@[bib "dex2021"]
def dex2021 : Citable := .article
  { title :=
      inlines!"Getting to the Point: Index Sets and Parallelism-Preserving Autodiff for " ++
      inlines!"Pointful Array Programming"
    authors := #[inlines!"Adam Paszke", inlines!"Daniel D. Johnson", inlines!"David Duvenaud",
      inlines!"Dimitrios Vytiniotis", inlines!"Alexey Radul", inlines!"Matthew J. Johnson",
      inlines!"Jonathan Ragan-Kelley", inlines!"Dougal Maclaurin"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2021
    month := none
    volume := inlines!"5"
    number := inlines!"ICFP"
    pages := some (1, 29)
    url := some "https://doi.org/10.1145/3473593" }

/-- Futhark, a purely functional array language compiled to GPU code. -/
@[bib "futhark2017"]
def futhark2017 : Citable := .inProceedings
  { title :=
      inlines!"Futhark: Purely Functional GPU-Programming with Nested Parallelism and In-Place " ++
      inlines!"Array Updates"
    authors := #[inlines!"Troels Henriksen", inlines!"Niels G. W. Serup", inlines!"Martin Elsman",
      inlines!"Fritz Henglein", inlines!"Cosmin E. Oancea"]
    year := 2017
    booktitle := inlines!"Programming Language Design and Implementation (PLDI)"
    url := some "https://doi.org/10.1145/3062341.3062354" }

/-- Remora, an array language whose types track array rank. -/
@[bib "remora2014"]
def remora2014 : Citable := .inProceedings
  { title := inlines!"An Array-Oriented Language with Static Rank Polymorphism"
    authors := #[inlines!"Justin Slepak", inlines!"Olin Shivers", inlines!"Panagiotis Manolios"]
    year := 2014
    booktitle := inlines!"European Symposium on Programming (ESOP)"
    url := some "https://doi.org/10.1007/978-3-642-54833-8_3" }

/-! ## Semantics and verification of automatic differentiation -/

/-- Certigrad, stochastic computation graphs in Lean with verified gradient estimates. -/
@[bib "certigrad2017"]
def certigrad2017 : Citable := .inProceedings
  { title := inlines!"Developing Bug-Free Machine Learning Systems With Formal Mathematics"
    authors := #[inlines!"Daniel Selsam", inlines!"Percy Liang", inlines!"David L. Dill"]
    year := 2017
    booktitle := inlines!"International Conference on Machine Learning (ICML)"
    url := some "https://proceedings.mlr.press/v70/selsam17a.html" }

/-- A differentiable programming language with denotational and operational semantics. -/
@[bib "abadiplotkin2020"]
def abadiplotkin2020 : Citable := .article
  { title := inlines!"A Simple Differentiable Programming Language"
    authors := #[inlines!"Martín Abadi", inlines!"Gordon D. Plotkin"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2020
    month := none
    volume := inlines!"4"
    number := inlines!"POPL"
    pages := some (1, 28)
    url := some "https://doi.org/10.1145/3371106" }

/-- Backpropagation as a program transformation of the simply typed lambda-calculus. -/
@[bib "brunelmazzapagani2020"]
def brunelmazzapagani2020 : Citable := .article
  { title := inlines!"Backpropagation in the Simply Typed Lambda-Calculus with Linear Negation"
    authors := #[inlines!"Aloïs Brunel", inlines!"Damiano Mazza", inlines!"Michele Pagani"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2020
    month := none
    volume := inlines!"4"
    number := inlines!"POPL"
    pages := some (1, 27)
    url := some "https://doi.org/10.1145/3371132" }

/-- Correctness of automatic differentiation for a higher-order language, by categorical gluing. -/
@[bib "huot2020"]
def huot2020 : Citable := .inProceedings
  { title :=
      inlines!"Correctness of Automatic Differentiation via Diffeologies and Categorical Gluing"
    authors := #[inlines!"Mathieu Huot", inlines!"Sam Staton", inlines!"Matthijs Vákár"]
    year := 2020
    booktitle := inlines!"Foundations of Software Science and Computation Structures (FoSSaCS)"
    url := some "https://doi.org/10.1007/978-3-030-45231-5_17" }

/-- A higher-order reverse mode proved correct and asymptotically efficient. -/
@[bib "krawiec2022"]
def krawiec2022 : Citable := .article
  { title :=
      inlines!"Provably Correct, Asymptotically Efficient, Higher-Order Reverse-Mode Automatic " ++
      inlines!"Differentiation"
    authors := #[inlines!"Faustyna Krawiec", inlines!"Simon Peyton Jones",
      inlines!"Neel Krishnaswami", inlines!"Tom Ellis", inlines!"Richard A. Eisenberg",
      inlines!"Andrew Fitzgibbon"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2022
    month := none
    volume := inlines!"6"
    number := inlines!"POPL"
    pages := some (1, 30)
    url := some "https://doi.org/10.1145/3498710" }

/-- Reverse mode as linearization followed by transposition. -/
@[bib "radul2023"]
def radul2023 : Citable := .article
  { title := inlines!"You Only Linearize Once: Tangents Transpose to Gradients"
    authors := #[inlines!"Alexey Radul", inlines!"Adam Paszke", inlines!"Roy Frostig",
      inlines!"Matthew J. Johnson", inlines!"Dougal Maclaurin"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2023
    month := none
    volume := inlines!"7"
    number := inlines!"POPL"
    pages := some (1246, 1274)
    url := some "https://doi.org/10.1145/3571236" }

/-- Automatic differentiation derived from a categorical specification. -/
@[bib "elliott2018"]
def elliott2018 : Citable := .article
  { title := inlines!"The Simple Essence of Automatic Differentiation"
    authors := #[inlines!"Conal Elliott"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2018
    month := none
    volume := inlines!"2"
    number := inlines!"ICFP"
    pages := some (1, 29)
    url := some "https://doi.org/10.1145/3236765" }

/-- What automatic differentiation computes at points where a function is not differentiable. -/
@[bib "lee2020"]
def lee2020 : Citable := .inProceedings
  { title := inlines!"On Correctness of Automatic Differentiation for Non-Differentiable Functions"
    authors := #[inlines!"Wonyeol Lee", inlines!"Hangyeol Yu", inlines!"Xavier Rival",
      inlines!"Hongseok Yang"]
    year := 2020
    booktitle := inlines!"Neural Information Processing Systems (NeurIPS)"
    url := some "https://arxiv.org/abs/2006.06903" }

/-! ## Floating-point error analysis -/

/-- A machine-checked theory of IEEE floating-point arithmetic in HOL Light. -/
@[bib "harrison1999"]
def harrison1999 : Citable := .inProceedings
  { title := inlines!"A Machine-Checked Theory of Floating Point Arithmetic"
    authors := #[inlines!"John Harrison"]
    year := 1999
    booktitle := inlines!"Theorem Proving in Higher Order Logics (TPHOLs)"
    url := some "https://doi.org/10.1007/3-540-48256-3_9" }

/-- Gappa, certified bounds on expressions with rounded operators. -/
@[bib "gappa2010"]
def gappa2010 : Citable := .article
  { title := inlines!"Certification of Bounds on Expressions Involving Rounded Operators"
    authors := #[inlines!"Marc Daumas", inlines!"Guillaume Melquiond"]
    journal := inlines!"ACM Transactions on Mathematical Software"
    year := 2010
    month := none
    volume := inlines!"37"
    number := inlines!"1"
    pages := some (1, 20)
    url := some "https://doi.org/10.1145/1644001.1644003" }

/-- FPTaylor, roundoff bounds from symbolic Taylor expansions. -/
@[bib "fptaylor2018"]
def fptaylor2018 : Citable := .article
  { title :=
      inlines!"Rigorous Estimation of Floating-Point Round-Off Errors with Symbolic Taylor " ++
      inlines!"Expansions"
    authors := #[inlines!"Alexey Solovyev", inlines!"Marek S. Baranowski", inlines!"Ian Briggs",
      inlines!"Charles Jacobsen", inlines!"Zvonimir Rakamarić", inlines!"Ganesh Gopalakrishnan"]
    journal := inlines!"ACM Transactions on Programming Languages and Systems"
    year := 2018
    month := none
    volume := inlines!"41"
    number := inlines!"1"
    pages := some (1, 39)
    url := some "https://doi.org/10.1145/3230733" }

/-- Daisy, a framework for analyzing and optimizing numerical programs. -/
@[bib "daisy2018"]
def daisy2018 : Citable := .inProceedings
  { title :=
      inlines!"Daisy - Framework for Analysis and Optimization of Numerical Programs (Tool " ++
      inlines!"Paper)"
    authors := #[inlines!"Eva Darulova", inlines!"Anastasiia Izycheva", inlines!"Fariha Nasir",
      inlines!"Fabian Ritter", inlines!"Heiko Becker", inlines!"Robert Bastian"]
    year := 2018
    booktitle := inlines!"Tools and Algorithms for the Construction and Analysis of Systems (TACAS)"
    url := some "https://doi.org/10.1007/978-3-319-89960-2_15" }

/-- VCFloat2, floating-point error analysis inside Coq. -/
@[bib "vcfloat2024"]
def vcfloat2024 : Citable := .inProceedings
  { title := inlines!"VCFloat2: Floating-Point Error Analysis in Coq"
    authors := #[inlines!"Andrew Appel", inlines!"Ariel Kellison"]
    year := 2024
    booktitle := inlines!"Certified Programs and Proofs (CPP)"
    url := some "https://doi.org/10.1145/3636501.3636953" }

/-- LAProof, Coq proofs of accuracy and correctness for linear algebra programs. -/
@[bib "laproof2023"]
def laproof2023 : Citable := .inProceedings
  { title :=
      inlines!"LAProof: A Library of Formal Proofs of Accuracy and Correctness for Linear " ++
      inlines!"Algebra Programs"
    authors := #[inlines!"Ariel E. Kellison", inlines!"Andrew W. Appel", inlines!"Mohit Tekriwal",
      inlines!"David Bindel"]
    year := 2023
    booktitle := inlines!"30th IEEE Symposium on Computer Arithmetic (ARITH)"
    url := some "https://doi.org/10.1109/ARITH58626.2023.00021" }

/-- NumFuzz, a type system that bounds rounding error. -/
@[bib "numfuzz2024"]
def numfuzz2024 : Citable := .article
  { title := inlines!"Numerical Fuzz: A Type System for Rounding Error Analysis"
    authors := #[inlines!"Ariel E. Kellison", inlines!"Justin Hsu"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2024
    month := none
    volume := inlines!"8"
    number := inlines!"PLDI"
    pages := some (1954, 1978)
    url := some "https://doi.org/10.1145/3656456" }

/-- Herbie, which rewrites floating-point expressions to improve their accuracy. -/
@[bib "herbie2015"]
def herbie2015 : Citable := .inProceedings
  { title := inlines!"Automatically Improving Accuracy for Floating Point Expressions"
    authors := #[inlines!"Pavel Panchekha", inlines!"Alex Sanchez-Stern", inlines!"James R. Wilcox",
      inlines!"Zachary Tatlock"]
    year := 2015
    booktitle := inlines!"Programming Language Design and Implementation (PLDI)"
    url := some "https://doi.org/10.1145/2737924.2737959" }

/-! ## Neural network verifiers and checking their results -/

/-- Reluplex, an SMT procedure for networks with ReLU activations. -/
@[bib "reluplex2017"]
def reluplex2017 : Citable := .inProceedings
  { title := inlines!"Reluplex: An Efficient SMT Solver for Verifying Deep Neural Networks"
    authors := #[inlines!"Guy Katz", inlines!"Clark Barrett", inlines!"David L. Dill",
      inlines!"Kyle Julian", inlines!"Mykel J. Kochenderfer"]
    year := 2017
    booktitle := inlines!"Computer Aided Verification (CAV)"
    url := some "https://doi.org/10.1007/978-3-319-63387-9_5" }

/-- Marabou, the verifier that succeeded Reluplex. -/
@[bib "marabou2019"]
def marabou2019 : Citable := .inProceedings
  { title := inlines!"The Marabou Framework for Verification and Analysis of Deep Neural Networks"
    authors := #[inlines!"Guy Katz", inlines!"Derek A. Huang", inlines!"Duligur Ibeling",
      inlines!"Kyle Julian", inlines!"Christopher Lazarus", inlines!"Rachel Lim",
      inlines!"Parth Shah", inlines!"Shantanu Thakoor", inlines!"Haoze Wu",
      inlines!"Aleksandar Zeljić", inlines!"David L. Dill", inlines!"Mykel J. Kochenderfer",
      inlines!"Clark Barrett"]
    year := 2019
    booktitle := inlines!"Computer Aided Verification (CAV)"
    url := some "https://doi.org/10.1007/978-3-030-25540-4_26" }

/-- AI2, robustness certification of neural networks by abstract interpretation. -/
@[bib "ai2018"]
def ai2018 : Citable := .inProceedings
  { title :=
      inlines!"AI2: Safety and Robustness Certification of Neural Networks with Abstract " ++
      inlines!"Interpretation"
    authors := #[inlines!"Timon Gehr", inlines!"Matthew Mirman", inlines!"Dana Drachsler-Cohen",
      inlines!"Petar Tsankov", inlines!"Swarat Chaudhuri", inlines!"Martin Vechev"]
    year := 2018
    booktitle := inlines!"IEEE Symposium on Security and Privacy (S&P)"
    url := some "https://doi.org/10.1109/SP.2018.00058" }

/-- DeepPoly, an abstract domain of polyhedra with one lower and one upper bound per neuron. -/
@[bib "deeppoly2019"]
def deeppoly2019 : Citable := .article
  { title := inlines!"An Abstract Domain for Certifying Neural Networks"
    authors := #[inlines!"Gagandeep Singh", inlines!"Timon Gehr", inlines!"Markus Püschel",
      inlines!"Martin Vechev"]
    journal := inlines!"Proceedings of the ACM on Programming Languages"
    year := 2019
    month := none
    volume := inlines!"3"
    number := inlines!"POPL"
    pages := some (1, 30)
    url := some "https://doi.org/10.1145/3290354" }

/-- Proof production for Marabou: checkable witnesses of unsatisfiability. -/
@[bib "isac2022"]
def isac2022 : Citable := .inProceedings
  { title := inlines!"Neural Network Verification with Proof Production"
    authors := #[inlines!"Omri Isac", inlines!"Clark Barrett", inlines!"Min Zhang",
      inlines!"Guy Katz"]
    year := 2022
    booktitle := inlines!"Formal Methods in Computer-Aided Design (FMCAD)"
    url := some "https://arxiv.org/abs/2206.00512" }

/-- A proof checker for neural network verification written and specified in Imandra. -/
@[bib "desmartin2023"]
def desmartin2023 : Citable := .inProceedings
  { title := inlines!"Towards a Certified Proof Checker for Deep Neural Network Verification"
    authors := #[inlines!"Remi Desmartin", inlines!"Omri Isac", inlines!"Grant Passmore",
      inlines!"Kathrin Stark", inlines!"Ekaterina Komendantskaya", inlines!"Guy Katz"]
    year := 2023
    booktitle := inlines!"Logic-Based Program Synthesis and Transformation (LOPSTR)"
    url := some "https://doi.org/10.1007/978-3-031-45784-5_13" }

/-! ## Testing deep learning libraries -/

/-- CRADLE, cross-backend differential testing of deep learning libraries. -/
@[bib "cradle2019"]
def cradle2019 : Citable := .inProceedings
  { title :=
      inlines!"CRADLE: Cross-Backend Validation to Detect and Localize Bugs in Deep Learning " ++
      inlines!"Libraries"
    authors := #[inlines!"Hung Viet Pham", inlines!"Thibaud Lutellier", inlines!"Weizhen Qi",
      inlines!"Lin Tan"]
    year := 2019
    booktitle := inlines!"International Conference on Software Engineering (ICSE)"
    url := some "https://doi.org/10.1109/ICSE.2019.00107" }

/-- LEMON, deep learning library testing with generated models. -/
@[bib "lemon2020"]
def lemon2020 : Citable := .inProceedings
  { title := inlines!"Deep Learning Library Testing via Effective Model Generation"
    authors := #[inlines!"Zan Wang", inlines!"Ming Yan", inlines!"Junjie Chen",
      inlines!"Shuang Liu", inlines!"Dongdi Zhang"]
    year := 2020
    booktitle :=
      inlines!"European Software Engineering Conference and Symposium on the Foundations of " ++
      inlines!"Software Engineering (ESEC/FSE)"
    url := some "https://doi.org/10.1145/3368089.3409761" }

/-- Audee, automated testing of deep learning frameworks. -/
@[bib "audee2020"]
def audee2020 : Citable := .inProceedings
  { title := inlines!"Audee: Automated Testing for Deep Learning Frameworks"
    authors := #[inlines!"Qianyu Guo", inlines!"Xiaofei Xie", inlines!"Yi Li",
      inlines!"Xiaoyu Zhang", inlines!"Yang Liu", inlines!"Xiaohong Li", inlines!"Chao Shen"]
    year := 2020
    booktitle := inlines!"Automated Software Engineering (ASE)"
    url := some "https://doi.org/10.1145/3324884.3416571" }

/-- FreeFuzz, API-level fuzzing of deep learning libraries with inputs mined from open source. -/
@[bib "freefuzz2022"]
def freefuzz2022 : Citable := .inProceedings
  { title := inlines!"Free Lunch for Testing: Fuzzing Deep-Learning Libraries from Open Source"
    authors := #[inlines!"Anjiang Wei", inlines!"Yinlin Deng", inlines!"Chenyuan Yang",
      inlines!"Lingming Zhang"]
    year := 2022
    booktitle := inlines!"International Conference on Software Engineering (ICSE)"
    url := some "https://doi.org/10.1145/3510003.3510041" }

/-! ## Machine learning in Lean -/

/-- Hopfield networks and Boltzmann machines formalized in Lean 4 (LPAR-26). -/
@[bib "hopfieldlean2025"]
def hopfieldlean2025 : Citable := .arXiv
  { title := inlines!"Formalized Hopfield Networks and Boltzmann Machines"
    authors := #[inlines!"Matteo Cipollina", inlines!"Michail Karatarakis", inlines!"Freek Wiedijk"]
    year := 2025
    id := "2512.07766" }

end TorchLeanBlueprint.Bib
