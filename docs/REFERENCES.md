# References

We wrote TorchLean's specifications by hand. Where one follows a paper, a book, a standard or a
documentation page, its docstring names the source, often with the equation, section or clause.
This file lists the sources that the docstrings under `TorchLean/` cite, each with the files that
cite it. The examples in `TorchLeanExamples/` name their sources in their own docstrings. The last
section lists papers that the guide's Related Work page cites and no docstring under `TorchLean/`
cites.

## Standards

- IEEE Std 754-2019, "IEEE Standard for Floating-Point Arithmetic",
  doi:10.1109/IEEESTD.2019.8766229. Specs cite clauses such as 3.4, 4.3.1, 5.12 and 9.6, or name the
  operations they follow.
  Specs: `TorchLean/CUDA/LibTorch/Buffer.lean`, `TorchLean/NN/Functional.lean`,
  `TorchLean/NN/RL/Numerics/Intervals.lean`, `TorchLean/NN/RL/Numerics/Returns.lean`,
  `TorchLean/NN/RL/Numerics/Types.lean`, `TorchLean/NN/RL/PolicyGradient.lean`,
  `TorchLean/NN/RL/ValueLearning.lean`, `TorchLean/NN/Tape.lean`,
  `TorchLean/NN/Tape/Lowering/BackwardDense.lean`, `TorchLean/Tensor/ConfiguredBinary.lean`,
  `TorchLean/Tensor/Context.lean`, `TorchLean/Tensor/Elementwise.lean`,
  `TorchLean/Tensor/FromFloat.lean`, `TorchLean/Tensor/Layers/Activation.lean`,
  `TorchLean/Tensor/Layers/Loss.lean`, `TorchLean/Tensor/Layers/Normalization.lean`,
  `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean`, `TorchLean/Tensor/Layers/Softmax.lean`,
  `TorchLean/Tensor/Numeric/Quotient.lean`, `TorchLean/Tensor/Reduce.lean`,
  `TorchLean/Tensor/Scatter.lean`, `TorchLean/Tensor/Window.lean`,
  `TorchLean/Verify/CROWN/BoundOps.lean`, `TorchLean/Verify/CROWN/BoundOps/Lawful.lean`,
  `TorchLean/Verify/CROWN/FlatBox/Transfer.lean`, `TorchLean/Verify/Certificate/CROWNNode.lean`,
  `TorchLean/Verify/Certificate/DecimalJSON.lean`, `TorchLean/Verify/Certificate/IBPNode.lean`,
  `TorchLean/Verify/Certificate/NodeReplay.lean`, `TorchLean/Verify/DecimalRounding.lean`,
  `TorchLean/Verify/Floats/IEEE754.lean`, `TorchLean/Verify/Floats/IEEE754/Expressions.lean`,
  `TorchLean/Verify/Floats/Rounded.lean`, `TorchLean/Verify/LibTorch/Contract.lean`,
  `TorchLean/Verify/LibTorch/TreeSum.lean`, `TorchLean/Verify/RuntimeApprox/RL/Backup.lean`,
  `TorchLean/Verify/RuntimeApprox/RL/Checked.lean`,
  `TorchLean/Verify/UniversalApproximation/BinaryMLP.lean` and
  `TorchLean/Verify/UniversalApproximation/BinaryMLP/Error.lean`.
- IEEE Std 1788-2015, "IEEE Standard for Interval Arithmetic", doi:10.1109/IEEESTD.2015.7140721.
  Specs: `TorchLean/NN/RL/Numerics/Intervals.lean` and `TorchLean/NN/RL/Numerics/Types.lean`.
- WG14 N1256, ISO/IEC 9899:TC3 Committee Draft (2007), the C99 text: clause 7.12 and Annexes F and
  G.
  Specs: `TorchLean/Tensor/Complex.lean`, `TorchLean/Tensor/ConfiguredBinary.lean`,
  `TorchLean/Tensor/ConfiguredBinary/Elementary.lean`,
  `TorchLean/Tensor/ConfiguredBinary/Frexp.lean`,
  `TorchLean/Tensor/ConfiguredBinary/InverseTrigonometric.lean`, `TorchLean/Tensor/Context.lean`,
  `TorchLean/Tensor/Context/Real.lean`, `TorchLean/Tensor/FromFloat.lean`,
  `TorchLean/Tensor/Numeric/Frexp.lean`, `TorchLean/Tensor/Numeric/InverseTrig.lean` and
  `TorchLean/Tensor/Numeric/InverseTrig/Real.lean`.
- WG14 N3096, the C23 working draft (2023): 7.12.11.1, 7.24.1.5 and F.3.
  Specs: `TorchLean/Tensor/Context.lean`, `TorchLean/Tensor/Numeric/Quotient.lean` and
  `TorchLean/Verify/DecimalRounding.lean`.

## Papers

- Agrawal and Goyal (2012), "Analysis of Thompson Sampling for the Multi-armed Bandit Problem",
  COLT 2012, PMLR 23, pp. 39.1-39.26, https://proceedings.mlr.press/v23/agrawal12.html.
  Specs: `TorchLean/NN/RL/Bandits.lean`.
- Ahrens, Demmel and Nguyen (2020), "Algorithms for Efficient Reproducible Floating Point
  Summation", ACM Transactions on Mathematical Software 46(3), doi:10.1145/3389360.
  Specs: `TorchLean/Verify/Floats/IEEE754/Reductions.lean`.
- Joshua Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints", arXiv:2305.13245.
  Specs: `TorchLean/NN/Models/CausalTransformer.lean`.
- Alshiekh, Bloem, Ehlers, Könighofer, Niekum and Topcu (2018), "Safe Reinforcement Learning via
  Shielding", AAAI 2018, 32(1), arXiv:1708.08611.
  Specs: `TorchLean/NN/RL/Environment/Safety.lean`.
- Amos (2026), "On numerical issues of divergences between nearly equal distributions",
  arXiv:2611.18511, Section 4.1.
  Specs: `TorchLean/NN/RL/PolicyGradient.lean` and `TorchLean/NN/RL/PolicyGradient/Real.lean`.
- Edward Anderson (2017), "Algorithm 978: Safe Scaling in the Level 1 BLAS", ACM Transactions on
  Mathematical Software 44(1), 1-28, doi:10.1145/3061665.
  Specs: `TorchLean/Tensor/LinearAlgebra/Algorithms.lean`.
- Martin Arjovsky, Soumith Chintala and Léon Bottou (2017), "Wasserstein Generative Adversarial
  Networks", ICML 2017, PMLR 70, pp. 214-223, arXiv:1701.07875.
  Specs: `TorchLean/NN/Models/GAN/Loss.lean`.
- Arthur and Vassilvitskii (2007), "k-means++: The Advantages of Careful Seeding",
  SODA 2007, pp. 1027-1035, doi:10.5555/1283383.1283494.
  Specs: `TorchLean/NN/Models/KMeans.lean`.
- Auer, Cesa-Bianchi and Fischer (2002), "Finite-time Analysis of the Multiarmed Bandit Problem",
  Machine Learning 47(2-3), 235-256, doi:10.1023/A:1013689704352.
  Specs: `TorchLean/NN/RL/Bandits.lean`.
- Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton (2016), "Layer Normalization",
  arXiv:1607.06450.
  Specs: `TorchLean/NN/Models/Transformer.lean`, `TorchLean/Tensor/Layers/Normalization.lean`,
  `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean` and
  `TorchLean/Verify/RuntimeApprox/NF/Normalization.lean`.
- Barron, Gnanapragasam and Tschannen (2026), "A Fix for Softmax and Cross-Entropy",
  arXiv:2610.31642.
  Specs: `TorchLean/Tensor/Layers/Activation.lean`, `TorchLean/Tensor/Layers/Loss.lean`,
  `TorchLean/Tensor/Layers/Loss/Axis.lean` and `TorchLean/Tensor/Layers/Softmax.lean`.
- Baum and Petrie (1966), "Statistical Inference for Probabilistic Functions of Finite State Markov
  Chains", Annals of Mathematical Statistics 37(6), 1554-1563, doi:10.1214/aoms/1177699147.
  Specs: `TorchLean/NN/Models/HMM.lean`.
- Atilim Gunes Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind
  (2018), "Automatic Differentiation in Machine Learning: a Survey", JMLR 18(153), 1-43,
  arXiv:1502.05767.
  Specs: `TorchLean/NN/Softmax/FDeriv.lean`, `TorchLean/NN/Softmax/Log.lean`,
  `TorchLean/NN/Tape/AdjointOp.lean`, `TorchLean/NN/VJPOp.lean` and
  `TorchLean/Verify/RuntimeApprox/NF/Softmax.lean`.
- Beck and Teboulle (2009), "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse
  Problems", SIAM Journal on Imaging Sciences 2(1), 183-202, doi:10.1137/080716542.
  Specs: `TorchLean/NN/Models/LinearRegression.lean`.
- Bengio, Ducharme, Vincent and Jauvin (2003), "A Neural Probabilistic Language Model", JMLR 3,
  1137-1155.
  Specs: `TorchLean/Tensor/Layers/Embedding.lean`.
- Bezanson, Edelman, Karpinski and Shah (2014), "Julia: A Fresh Approach to Numerical Computing",
  arXiv:1411.1607.
  Specs: `TorchLean/Tensor/Context.lean`.
- Blackwell (1965), "Discounted Dynamic Programming", Annals of Mathematical Statistics 36(1),
  226-235, doi:10.1214/aoms/1177700285.
  Specs: `TorchLean/NN/RL/MDP/Bellman.lean`.
- Blanchard, Higham and Higham (2019), "Accurate Computation of the Log-Sum-Exp and Softmax
  Functions", arXiv:1909.03469.
  Specs: `TorchLean/Tensor/Layers/Activation.lean` and `TorchLean/Tensor/Layers/Softmax.lean`.
- Blanchard, Higham and Mary (2020), "A Class of Fast and Accurate Summation Algorithms", SIAM J.
  Sci. Comput. 42(3), A1541-A1557, doi:10.1137/19M1257780.
  Specs: `TorchLean/Tensor/Reduce/FusedDot.lean`, `TorchLean/Tensor/Reduce/ReduceOrder.lean`,
  `TorchLean/Tensor/Reduce/Schedule.lean` and `TorchLean/Verify/Reveal/Record.lean`.
- Boldo and Melquiond (2011), "Flocq: A Unified Library for Proving Floating-Point Algorithms in
  Coq", ARITH 2011, pp. 243-252, doi:10.1109/ARITH.2011.40.
  Specs: `TorchLean/Tensor/NF.lean`, `TorchLean/Verify/Floats/Rounded.lean`,
  `TorchLean/Verify/Floats/IEEE754/Expressions.lean` and
  `TorchLean/Verify/Floats/IEEE754/Reductions.lean`.
- Bottou and Bengio (1995), "Convergence Properties of the K-Means Algorithms", NIPS 1994.
  Specs: `TorchLean/NN/Models/KMeans.lean`.
- Bousquet and Elisseeff (2002), "Stability and Generalization", JMLR 2.
  Specs: `TorchLean/NN/LearningTheory/Stability.lean`.
- G. E. P. Box and Mervin E. Muller (1958), "A Note on the Generation of Random Normal Deviates",
  Annals of Mathematical Statistics 29(2), 610-611, doi:10.1214/aoms/1177706645.
  Specs: `TorchLean/Tensor/Random.lean`.
- Breiman, Friedman, Olshen and Stone (1984), "Classification and Regression Trees", Wadsworth,
  Belmont, CA.
  Specs: `TorchLean/NN/Models/DecisionTree.lean`.
- Breiman (2001), "Random Forests", Machine Learning 45(1), 5-32, doi:10.1023/A:1010933404324.
  Specs: `TorchLean/NN/Models/RandomForest.lean`.
- Brockman et al. (2016), "OpenAI Gym", arXiv:1606.01540.
  Specs: `TorchLean/NN/RL/Boundary.lean`, `TorchLean/NN/RL/Gymnasium/Client.lean` and
  `TorchLean/NN/RL/Gymnasium/Session.lean`.
- Browne et al. (2012), "A Survey of Monte Carlo Tree Search Methods", IEEE Transactions on
  Computational Intelligence and AI in Games 4(1), 1-43, doi:10.1109/TCIAIG.2012.2186810.
  Specs: `TorchLean/NN/RL/Search.lean` and `TorchLean/NN/RL/Search/Properties.lean`.
- Chapelle (2007), "Training a Support Vector Machine in the Primal", Neural Computation 19(5),
  1155-1178, doi:10.1162/neco.2007.19.5.1155.
  Specs: `TorchLean/NN/Models/SVM.lean`.
- Chen and Guestrin (2016), "XGBoost: A Scalable Tree Boosting System", KDD 2016, pp. 785-794,
  doi:10.1145/2939672.2939785, arXiv:1603.02754.
  Specs: `TorchLean/NN/Models/GradientBoostedTrees.lean`.
- Kyunghyun Cho, Bart van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger
  Schwenk and Yoshua Bengio (2014), "Learning Phrase Representations using RNN Encoder-Decoder for
  Statistical Machine Translation", EMNLP 2014, pp. 1724-1734, doi:10.3115/v1/D14-1179.
  Specs: `TorchLean/NN/Models/Recurrent.lean` and `TorchLean/Tensor/Layers/GRU.lean`.
- Christodoulou (2019), "Soft Actor-Critic for Discrete Action Settings", arXiv:1910.07207.
  Specs: `TorchLean/NN/RL/PolicyGradient.lean`.
- Chung, Gulcehre, Cho and Bengio (2014), "Empirical Evaluation of Gated Recurrent Neural Networks
  on Sequence Modeling", NIPS 2014 Deep Learning and Representation Learning Workshop,
  arXiv:1412.3555.
  Specs: `TorchLean/Tensor/Layers/GRU.lean`.
- Matteo Cipollina, Michail Karatarakis and Freek Wiedijk (2025), "Formalized Hopfield Networks and
  Boltzmann Machines", LPAR-26, EPiC Series in Computing, arXiv:2512.07766.
  Specs: `TorchLean/NN/Dynamics.lean` and `TorchLean/NN/Models/Hopfield.lean`.
- Clevert, Unterthiner and Hochreiter (2016), "Fast and Accurate Deep Network Learning by
  Exponential Linear Units (ELUs)", ICLR 2016, arXiv:1511.07289.
  Specs: `TorchLean/Tensor/Layers/Activation.lean`.
- Cohen, Rosenfeld and Kolter (2019), "Certified Adversarial Robustness via Randomized Smoothing",
  ICML 2019.
  Specs: `TorchLean/NN/Robustness.lean`.
- Cortes and Vapnik (1995), "Support-Vector Networks", Machine Learning 20(3), 273-297,
  doi:10.1007/BF00994018.
  Specs: `TorchLean/NN/Models/SVM.lean`.
- Cover and Hart (1967), "Nearest Neighbor Pattern Classification", IEEE Transactions on Information
  Theory 13(1), 21-27, doi:10.1109/TIT.1967.1053964.
  Specs: `TorchLean/NN/Models/KNN.lean`.
- Dao, Fu, Ermon, Rudra and Ré (2022), "FlashAttention: Fast and Memory-Efficient Exact Attention
  with IO-Awareness", arXiv:2205.14135.
  Specs: `TorchLean/Tensor/Layers/Attention.lean`.
- Dao (2023), "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
  arXiv:2307.08691.
  Specs: `TorchLean/Tensor/Layers/Attention.lean` and `TorchLean/Tensor/Layers/Softmax.lean`.
- Tri Dao and Albert Gu (2024), "Transformers are SSMs: Generalized Models and Efficient Algorithms
  Through Structured State Space Duality" (Mamba-2), ICML 2024, arXiv:2405.21060.
  Specs: `TorchLean/NN/Models/Mamba/Block.lean`, `TorchLean/NN/StateSpace/Causality.lean` and
  `TorchLean/Tensor/Layers/StateSpace.lean`.
- Demmel and Nguyen (2013), "Fast Reproducible Floating-Point Summation", ARITH 2013,
  doi:10.1109/ARITH.2013.9.
  Specs: `TorchLean/Verify/Floats/IEEE754/Reductions.lean`.
- Dempster, Laird and Rubin (1977), "Maximum Likelihood from Incomplete Data via the EM Algorithm",
  Journal of the Royal Statistical Society, Series B 39(1), doi:10.1111/j.2517-6161.1977.tb01600.x.
  Specs: `TorchLean/NN/Models/GMM.lean`.
- Devlin, Chang, Lee and Toutanova (2019), "BERT: Pre-training of Deep Bidirectional Transformers
  for Language Understanding", NAACL 2019, arXiv:1810.04805.
  Specs: `TorchLean/NN/Models/BERT.lean`.
- Dinh, Sohl-Dickstein and Bengio (2017), "Density estimation using Real NVP", ICLR 2017,
  arXiv:1605.08803.
  Specs: `TorchLean/NN/Models/NormalizingFlow.lean`.
- Alexey Dosovitskiy et al. (2021), "An Image is Worth 16x16 Words: Transformers for Image
  Recognition at Scale", ICLR 2021, arXiv:2010.11929.
  Specs: `TorchLean/NN/Models/ViT.lean`.
- Duchi, Hazan and Singer (2011), "Adaptive Subgradient Methods for Online Learning and Stochastic
  Optimization", JMLR 12(61), 2121-2159, https://jmlr.org/papers/v12/duchi11a.html.
  Specs: `TorchLean/NN/Optimizer/Update.lean`.
- Richard Durstenfeld (1964), "Algorithm 235: Random permutation", Communications of the ACM 7(7),
  420, doi:10.1145/364520.364540.
  Specs: `TorchLean/Tensor/Random/Permutation.lean`.
- Dwork, McSherry, Nissim and Smith (2006), "Calibrating Noise to Sensitivity in Private Data
  Analysis", TCC 2006.
  Specs: `TorchLean/NN/LearningTheory/DifferentialPrivacy.lean`.
- Elfwing, Uchibe and Doya (2017), "Sigmoid-Weighted Linear Units for Neural Network Function
  Approximation in Reinforcement Learning", arXiv:1702.03118.
  Specs: `TorchLean/Tensor/Layers/Activation.lean`.
- Elliott (2018), "The Simple Essence of Automatic Differentiation", Proc. ACM Program. Lang.
  2 (ICFP), pp. 1-29, doi:10.1145/3236765, arXiv:1804.00746.
  Specs: `TorchLean/Tensor/Context.lean`.
- Jeffrey L. Elman (1990), "Finding Structure in Time", Cognitive Science 14(2), 179-211,
  doi:10.1207/s15516709cog1402_1.
  Specs: `TorchLean/Tensor/Layers/RNN.lean`.
- Fedus, Zoph and Shazeer (2022), "Switch Transformers: Scaling to Trillion Parameter Models with
  Simple and Efficient Sparsity", JMLR 23, arXiv:2101.03961.
  Specs: `TorchLean/NN/MoE.lean`.
- Agner Fog (2018), "NaN payload propagation - unresolved issues", background document of the IEEE
  754-2019 revision,
  https://grouper.ieee.org/groups/msc/ANSI_IEEE-Std-754-2019/background/nan-propagation.pdf.
  Specs: `TorchLean/Tensor/Numeric/Widening.lean`.
- Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", Annals of
  Statistics 29(5), 1189-1232, doi:10.1214/aos/1013203451.
  Specs: `TorchLean/NN/Models/GradientBoostedTrees.lean`.
- Fujimoto, van Hoof and Meger (2018), "Addressing Function Approximation Error in Actor-Critic
  Methods", ICML 2018, arXiv:1802.09477.
  Specs: `TorchLean/NN/Models/ContinuousControl.lean`, `TorchLean/NN/RL/OffPolicy.lean`,
  `TorchLean/NN/RL/OffPolicy/Autograd.lean`, `TorchLean/NN/RL/ValueLearning.lean` and
  `TorchLean/NN/RL/ValueLearning/Targets.lean`.
- Gers, Schmidhuber and Cummins (2000), "Learning to Forget: Continual Prediction with LSTM", Neural
  Computation 12(10), 2451-2471, doi:10.1162/089976600300015015.
  Specs: `TorchLean/Tensor/Layers/LSTM.lean`.
- Glorot and Bengio (2010), "Understanding the difficulty of training deep feedforward neural
  networks", AISTATS 2010.
  Specs: `TorchLean/NN/Init/Scheme.lean` and `TorchLean/NN/Layer/Recurrent.lean`.
- Goldberg (1991), "What Every Computer Scientist Should Know About Floating-Point Arithmetic", ACM
  Computing Surveys 23(1), 5-48, doi:10.1145/103162.103163.
  Specs: `TorchLean/NN/RL/Numerics/Types.lean`, `TorchLean/Verify/Floats/IEEE754/Expressions.lean`,
  `TorchLean/Verify/Floats/IEEE754/Reductions.lean`,
  `TorchLean/Verify/RuntimeApprox/RL/Backup.lean`, `TorchLean/Verify/RuntimeApprox/RL/Checked.lean`,
  `TorchLean/Verify/UniversalApproximation/BinaryMLP.lean` and
  `TorchLean/Verify/UniversalApproximation/BinaryMLP/Error.lean`.
- Ian J. Goodfellow et al. (2014), "Generative Adversarial Nets", NIPS 2014, arXiv:1406.2661.
  Specs: `TorchLean/NN/Models/GAN.lean` and `TorchLean/NN/Models/GAN/Loss.lean`.
- Goodfellow, Shlens and Szegedy (2015), "Explaining and Harnessing Adversarial Examples", ICLR
  2015.
  Specs: `TorchLean/NN/Robustness.lean`.
- Gowal, Dvijotham, Stanforth, Bunel, Qin, Uesato, Arandjelović, Mann and Kohli (2018), "On the
  Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models",
  arXiv:1810.12715.
  Specs: `TorchLean/NN/IR/Record.lean`, `TorchLean/Verify/CROWN/Activation.lean`,
  `TorchLean/Verify/CROWN/MLP.lean`, `TorchLean/Verify/CROWN/Op/Cert.lean`,
  `TorchLean/Verify/CROWN/Op/Exec.lean` and `TorchLean/Verify/Certificate/IBP.lean`.
- Albert Gu, Karan Goel and Christopher Ré (2022), "Efficiently Modeling Long Sequences with
  Structured State Spaces", ICLR 2022, arXiv:2111.00396.
  Specs: `TorchLean/NN/Models/S4.lean`, `TorchLean/NN/StateSpace.lean` and
  `TorchLean/Tensor/Layers/StateSpace.lean`.
- Albert Gu and Tri Dao (2024), "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
  COLM 2024, arXiv:2312.00752.
  Specs: `TorchLean/NN/Models/Mamba.lean`, `TorchLean/NN/Models/Mamba/Block.lean`,
  `TorchLean/NN/Models/Mamba/Recurrence.lean`, `TorchLean/NN/StateSpace.lean`,
  `TorchLean/NN/StateSpace/Causality.lean` and `TorchLean/Tensor/Layers/StateSpace.lean`.
- Haarnoja, Zhou, Abbeel and Levine (2018), "Soft Actor-Critic: Off-Policy Maximum Entropy Deep
  Reinforcement Learning with a Stochastic Actor", ICML 2018, arXiv:1801.01290.
  Specs: `TorchLean/NN/RL/OffPolicy/Autograd.lean` and `TorchLean/NN/RL/ValueLearning.lean`.
- Haarnoja, Zhou, Hartikainen et al. (2018), "Soft Actor-Critic Algorithms and Applications",
  arXiv:1812.05905.
  Specs: `TorchLean/NN/Models/ContinuousControl.lean`, `TorchLean/NN/RL/OffPolicy.lean`,
  `TorchLean/NN/RL/OffPolicy/Autograd.lean`, `TorchLean/NN/RL/PolicyGradient.lean`,
  `TorchLean/NN/RL/ValueLearning.lean` and `TorchLean/NN/RL/ValueLearning/Targets.lean`.
- Hallman and Ipsen (2021), "Deterministic and Probabilistic Error Bounds for Floating Point
  Summation Algorithms", arXiv:2107.01604.
  Specs: `TorchLean/Tensor/Reduce/Schedule.lean` and `TorchLean/Verify/Reveal/Record.lean`.
- Hardt, Recht and Singer (2016), "Train faster, generalize better: Stability of stochastic gradient
  descent", ICML 2016.
  Specs: `TorchLean/NN/LearningTheory/Stability.lean`.
- van Hasselt (2010), "Double Q-learning", NIPS 2010, pp. 2613-2621.
  Specs: `TorchLean/NN/RL/Tabular.lean`.
- van Hasselt, Guez and Silver (2016), "Deep Reinforcement Learning with Double Q-learning", AAAI
  2016, arXiv:1509.06461.
  Specs: `TorchLean/NN/RL/DQN.lean`, `TorchLean/NN/RL/DQN/Agent.lean` and
  `TorchLean/NN/RL/ValueLearning.lean`.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun (2015), "Delving Deep into Rectifiers:
  Surpassing Human-Level Performance on ImageNet Classification", ICCV 2015.
  Specs: `TorchLean/NN/Init/Scheme.lean`.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun (2016), "Deep Residual Learning for Image
  Recognition", CVPR 2016, pp. 770-778, doi:10.1109/CVPR.2016.90, arXiv:1512.03385.
  Specs: `TorchLean/NN/Models/ResNet.lean` and `TorchLean/NN/Models/Transformer.lean`.
- Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár and Ross Girshick (2022), "Masked
  Autoencoders Are Scalable Vision Learners", CVPR 2022, pp. 15979-15988,
  doi:10.1109/CVPR52688.2022.01553, arXiv:2111.06377.
  Specs: `TorchLean/NN/Models/MaskedPatchReconstructor.lean`.
- Hein and Andriushchenko (2017), "Formal Guarantees on the Robustness of a Classifier against
  Adversarial Manipulation", NIPS 2017.
  Specs: `TorchLean/NN/Robustness.lean`.
- Dan Hendrycks and Kevin Gimpel (2016), "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415.
  Specs: `TorchLean/NN/NormalCDF.lean`, `TorchLean/Tensor/Layers/Activation.lean`,
  `TorchLean/Tensor/Op/Pointwise.lean`, `TorchLean/Tensor/Op/Pointwise/Real.lean` and
  `TorchLean/Tensor/Op/Table.lean`.
- Higham (1993), "The Accuracy of Floating Point Summation", SIAM J. Sci. Comput. 14(4), 783-799,
  doi:10.1137/0914050.
  Specs: `TorchLean/Tensor/Reduce/FusedDot.lean`, `TorchLean/Tensor/Reduce/ReduceOrder.lean`,
  `TorchLean/Tensor/Reduce/Schedule.lean`, `TorchLean/Tensor/Reduce/TreeError.lean`,
  `TorchLean/Tensor/Reduce/WideSum.lean`, `TorchLean/Tensor/Reduce/ZeroStart.lean`,
  `TorchLean/Verify/Floats/IEEE754/Reductions.lean`, `TorchLean/Verify/Reveal/Basic.lean`,
  `TorchLean/Verify/Reveal/Bound.lean` and `TorchLean/Verify/Reveal/Record.lean`.
- William L. Hamilton, Rex Ying and Jure Leskovec (2017), "Inductive Representation Learning on
  Large Graphs", NeurIPS 2017, arXiv:1706.02216.
  Specs: `TorchLean/NN/Models/GraphSAGE.lean`.
- Hinton, with Srivastava and Swersky, "Neural Networks for Machine Learning", lecture 6e slides,
  https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf.
  Specs: `TorchLean/NN/Optimizer/Config.lean` and `TorchLean/NN/Optimizer/Update.lean`.
- Jonathan Ho, Ajay Jain and Pieter Abbeel (2020), "Denoising Diffusion Probabilistic Models",
  NeurIPS 2020, arXiv:2006.11239.
  Specs: `TorchLean/NN/Models/Diffusion.lean`, `TorchLean/NN/Models/Diffusion/ForwardProcess.lean`,
  `TorchLean/NN/Models/Diffusion/ForwardProcess/Gaussian.lean`,
  `TorchLean/NN/Models/Diffusion/ImageDDIM/Training.lean`,
  `TorchLean/NN/Models/Diffusion/Loss.lean`, `TorchLean/NN/Models/Diffusion/NoisePredictor.lean`,
  `TorchLean/NN/Models/Diffusion/ReverseDDPM.lean`, `TorchLean/NN/Models/Diffusion/Samplers.lean`
  and `TorchLean/NN/Models/Diffusion/Schedule.lean`.
- Hochreiter and Schmidhuber (1997), "Long Short-Term Memory", Neural Computation 9(8), 1735-1780,
  doi:10.1162/neco.1997.9.8.1735.
  Specs: `TorchLean/Tensor/Layers/LSTM.lean`.
- Hoerl and Kennard (1970), "Ridge Regression: Biased Estimation for Nonorthogonal Problems",
  Technometrics 12(1), 55-67, doi:10.1080/00401706.1970.10488634.
  Specs: `TorchLean/NN/Models/LinearRegression.lean`.
- Hopfield (1982), "Neural networks and physical systems with emergent collective computational
  abilities", Proceedings of the National Academy of Sciences 79(8), 2554-2558.
  Specs: `TorchLean/NN/Models/Hopfield.lean` and `TorchLean/NN/Models/Hopfield/Energy.lean`.
- Hopfield (1984), "Neurons with graded response have collective computational properties like those
  of two-state neurons", Proceedings of the National Academy of Sciences 81(10), 3088-3092.
  Specs: `TorchLean/NN/Models/Hopfield.lean`.
- Hotelling (1933), "Analysis of a complex of statistical variables into principal components",
  Journal of Educational Psychology 24(6), 417-441, doi:10.1037/h0071325.
  Specs: `TorchLean/NN/Models/PCA.lean`.
- Hu, Shen and Sun (2018), "Squeeze-and-Excitation Networks", CVPR 2018, arXiv:1709.01507.
  Specs: `TorchLean/NN/Models/MobileNet.lean`.
- Hu et al. (2021), "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685.
  Specs: `TorchLean/NN/LoRA.lean`.
- Huang, Liu, van der Maaten and Weinberger (2017), "Densely Connected Convolutional Networks", CVPR
  2017, arXiv:1608.06993.
  Specs: `TorchLean/NN/Models/DenseNet.lean`.
- Huber (1964), "Robust Estimation of a Location Parameter", Annals of Mathematical Statistics
  35(1), 73-101, doi:10.1214/aoms/1177703732.
  Specs: `TorchLean/Tensor/Layers/Loss.lean`.
- Hwang, Lee, Park, Park and Saad (2025), "Floating-Point Neural Networks Are Provably Robust
  Universal Approximators", arXiv:2506.16065.
  Specs: `TorchLean/Verify/Approximation/FloatInterval/Semantics.lean`.
- Ioffe and Szegedy (2015), "Batch Normalization: Accelerating Deep Network Training by Reducing
  Internal Covariate Shift", arXiv:1502.03167.
  Specs: `TorchLean/Tensor/Layers/Normalization.lean` and
  `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean`.
- Jiang et al. (2024), "Mixtral of Experts", arXiv:2401.04088.
  Specs: `TorchLean/Tensor/Layers/MoE.lean`.
- Jordan, Jin, Boza, You, Cesista, Newhouse and Bernstein (2024), "Muon: An optimizer for hidden
  layers in neural networks", blog post, https://kellerjordan.github.io/posts/muon/.
  Specs: `TorchLean/NN/Optimizer/Muon.lean`, `TorchLean/NN/Optimizer/Muon/NewtonSchulz.lean` and
  `TorchLean/NN/Optimizer/Update.lean`.
- W. Kahan (1987), "Branch Cuts for Complex Elementary Functions, or Much Ado About Nothing's Sign
  Bit", in A. Iserles and M. J. D. Powell (eds.), The State of the Art in Numerical Analysis, Inst.
  Math. Appl. Conf. Ser., New Ser. 9, Clarendon Press, Oxford, 165-211.
  Specs: `TorchLean/Tensor/Complex.lean`.
- Ke, Meng, Finley, Wang, Chen, Ma, Ye and Liu (2017), "LightGBM: A Highly Efficient Gradient
  Boosting Decision Tree", NIPS 2017.
  Specs: `TorchLean/NN/Models/GradientBoostedTrees.lean`.
- Diederik P. Kingma and Max Welling (2014), "Auto-Encoding Variational Bayes", ICLR 2014,
  arXiv:1312.6114.
  Specs: `TorchLean/NN/Latent.lean`, `TorchLean/NN/Models/VAE.lean`,
  `TorchLean/NN/Models/VAE/Autograd.lean` and `TorchLean/NN/Models/VAE/Elbo.lean`.
- Kingma and Ba (2015), "Adam: A Method for Stochastic Optimization", ICLR 2015, arXiv:1412.6980.
  Specs: `TorchLean/NN/Optimizer/Config.lean`, `TorchLean/NN/Optimizer/Update.lean` and
  `TorchLean/Verify/RuntimeApprox/NF/Optimizers.lean`.
- Kingma and Dhariwal (2018), "Glow: Generative Flow with Invertible 1x1 Convolutions", NeurIPS
  2018, arXiv:1807.03039.
  Specs: `TorchLean/NN/Models/NormalizingFlow.lean`.
- Kipf and Welling (2017), "Semi-Supervised Classification with Graph Convolutional Networks", ICLR
  2017, arXiv:1609.02907.
  Specs: `TorchLean/NN/Models/GCN.lean`.
- Kocsis and Szepesvári (2006), "Bandit Based Monte-Carlo Planning", ECML 2006,
  doi:10.1007/11871842_29.
  Specs: `TorchLean/NN/RL/Search.lean`.
- Krizhevsky, Sutskever and Hinton (2012), "ImageNet Classification with Deep Convolutional Neural
  Networks", NIPS 2012.
  Specs: `TorchLean/NN/Models/CNN.lean`.
- LeCun, Bottou, Bengio and Haffner (1998), "Gradient-based learning applied to document
  recognition", Proceedings of the IEEE 86(11), 2278-2324, doi:10.1109/5.726791.
  Specs: `TorchLean/NN/Models/CNN.lean`.
- Leshno, Lin, Pinkus and Schocken (1993), "Multilayer feedforward networks with a nonpolynomial
  activation function can approximate any function", Neural Networks 6(6).
  Specs: `TorchLean/NN/UniversalApproximation.lean`.
- Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew
  Stuart and Anima Anandkumar (2021), "Fourier Neural Operator for Parametric Partial Differential
  Equations", ICLR 2021, arXiv:2010.08895.
  Specs: `TorchLean/NN/Models/FNO.lean` and `TorchLean/NN/Models/FNO/Block.lean`.
- Lillicrap et al. (2015), "Continuous Control with Deep Reinforcement Learning", ICLR 2016,
  arXiv:1509.02971.
  Specs: `TorchLean/NN/Models/ContinuousControl.lean`, `TorchLean/NN/RL/DQN.lean`,
  `TorchLean/NN/RL/OffPolicy.lean`, `TorchLean/NN/RL/OffPolicy/Autograd.lean`,
  `TorchLean/NN/RL/ValueLearning.lean` and `TorchLean/NN/RL/ValueLearning/Targets.lean`.
- Lin (1992), "Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and
  Teaching", Machine Learning 8(3-4), 293-321, doi:10.1007/BF00992699.
  Specs: `TorchLean/NN/RL/Replay.lean`.
- Liu and Nocedal (1989), "On the limited memory BFGS method for large scale optimization",
  Mathematical Programming 45, 503-528, doi:10.1007/BF01589116.
  Specs: `TorchLean/NN/Optimizer/LBFGS.lean`.
- Liu et al. (2025), "KAN: Kolmogorov-Arnold Networks", ICLR 2025, arXiv:2404.19756.
  Specs: `TorchLean/NN/Models/KAN.lean`.
- Lloyd (1982), "Least squares quantization in PCM", IEEE Transactions on Information Theory 28(2),
  129-137, doi:10.1109/TIT.1982.1056489.
  Specs: `TorchLean/NN/Models/KMeans.lean`.
- Loshchilov and Hutter (2019), "Decoupled Weight Decay Regularization", ICLR 2019,
  arXiv:1711.05101.
  Specs: `TorchLean/NN/Optimizer/Config.lean`, `TorchLean/NN/Optimizer/GD/Convergence.lean`,
  `TorchLean/NN/Optimizer/Update.lean` and `TorchLean/Verify/RuntimeApprox/NF/Optimizers.lean`.
- Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang and George Em Karniadakis (2021), "Learning
  nonlinear operators via DeepONet based on the universal approximation theorem of operators",
  Nature Machine Intelligence 3, 218-229, arXiv:1910.03193.
  Specs: `TorchLean/NN/Models/DeepONet.lean`.
- Madry et al. (2017), "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018.
  Specs: `TorchLean/NN/Robustness.lean`.
- Xudong Mao et al. (2017), "Least Squares Generative Adversarial Networks", ICCV 2017,
  arXiv:1611.04076.
  Specs: `TorchLean/NN/Models/GAN.lean` and `TorchLean/NN/Models/GAN/Loss.lean`.
- George Marsaglia and Wai Wan Tsang (2000), "A simple method for generating gamma variables",
  ACM Transactions on Mathematical Software 26(3), 363-372, doi:10.1145/358407.358414.
  Specs: `TorchLean/Tensor/Random/Gamma.lean`.
- McCormick (1976), "Computability of global solutions to factorable nonconvex programs: Part I.
  Convex underestimating problems", Mathematical Programming 10(1), 147-175, doi:10.1007/BF01580665.
  Specs: `TorchLean/Verify/CROWN/Op/ExecCROWN.lean`.
- Mikolov, Chen, Corrado and Dean (2013), "Efficient Estimation of Word Representations in Vector
  Space", arXiv:1301.3781.
  Specs: `TorchLean/NN/Models/Word2Vec.lean` and `TorchLean/Tensor/Layers/Embedding.lean`.
- Mikolov, Sutskever, Chen, Corrado and Dean (2013), "Distributed Representations of Words and
  Phrases and their Compositionality", NIPS 2013, arXiv:1310.4546.
  Specs: `TorchLean/NN/Models/Word2Vec.lean`.
- Mnih et al. (2015), "Human-level control through deep reinforcement learning", Nature 518(7540),
  529-533, doi:10.1038/nature14236.
  Specs: `TorchLean/NN/RL/DQN.lean`, `TorchLean/NN/RL/DQN/Agent.lean`,
  `TorchLean/NN/RL/DQN/Autograd.lean`, `TorchLean/NN/RL/DQN/SoftUpdate.lean`,
  `TorchLean/NN/RL/Replay.lean` and `TorchLean/NN/RL/ValueLearning.lean`.
- Mnih et al. (2016), "Asynchronous Methods for Deep Reinforcement Learning", ICML 2016,
  arXiv:1602.01783.
  Specs: `TorchLean/NN/RL/Backup.lean`, `TorchLean/NN/RL/PPO/Rollout.lean`,
  `TorchLean/NN/RL/PPO/Training.lean`, `TorchLean/NN/RL/PolicyGradient.lean`,
  `TorchLean/NN/RL/PolicyGradient/Autograd.lean` and `TorchLean/NN/RL/PolicyGradient/Real.lean`.
- Murphy (2007), "Conjugate Bayesian analysis of the Gaussian distribution", technical note,
  https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf.
  Specs: `TorchLean/NN/RL/Bandits/Posterior.lean`.
- Nair and Hinton (2010), "Rectified Linear Units Improve Restricted Boltzmann Machines", ICML 2010.
  Specs: `TorchLean/Tensor/Layers/Activation.lean`.
- Nocedal (1980), "Updating quasi-Newton matrices with limited storage", Mathematics of
  Computation 35(151), 773-782, doi:10.1090/S0025-5718-1980-0572855-7.
  Specs: `TorchLean/NN/Optimizer/LBFGS.lean`.
- Nocedal and Wright (2006), Numerical Optimization, 2nd ed., Springer, algorithms 3.5 and 3.6
  (the strong Wolfe line search with zoom).
  Specs: `TorchLean/NN/Optimizer/LBFGS.lean`.
- Aaron van den Oord, Oriol Vinyals and Koray Kavukcuoglu (2017), "Neural Discrete Representation
  Learning", NIPS 2017, arXiv:1711.00937.
  Specs: `TorchLean/NN/Latent.lean`, `TorchLean/NN/Models/VQVAE.lean`,
  `TorchLean/NN/Models/VQVAE/Autograd.lean` and `TorchLean/NN/Models/VQVAE/Loss.lean`.
- Pearson (1901), "On Lines and Planes of Closest Fit to Systems of Points in Space", The London,
  Edinburgh, and Dublin Philosophical Magazine and Journal of Science 2(11), 559-572,
  doi:10.1080/14786440109462720.
  Specs: `TorchLean/NN/Models/PCA.lean`.
- Pinkus (1999), "Approximation theory of the MLP model in neural networks", Acta Numerica 8.
  Specs: `TorchLean/NN/UniversalApproximation.lean`.
- Polyak and Juditsky (1992), "Acceleration of Stochastic Approximation by Averaging", SIAM J.
  Control Optim. 30(4), 838-855, doi:10.1137/0330046.
  Specs: `TorchLean/NN/RL/DQN.lean` and `TorchLean/NN/RL/DQN/SoftUpdate.lean`.
- Ofir Press and Lior Wolf (2017), "Using the Output Embedding to Improve Language Models", EACL
  2017, arXiv:1608.05859.
  Specs: `TorchLean/NN/Models/CausalTransformer/LanguageModel.lean`.
- Rabiner (1989), "A Tutorial on Hidden Markov Models and Selected Applications in Speech
  Recognition", Proceedings of the IEEE 77(2), 257-286, doi:10.1109/5.18626.
  Specs: `TorchLean/NN/Models/HMM.lean`.
- Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei and Ilya Sutskever (2019),
  "Language Models are Unsupervised Multitask Learners", OpenAI report.
  Specs: `TorchLean/NN/Models/CausalTransformer.lean`.
- Radford et al. (2021), "Learning Transferable Visual Models From Natural Language Supervision",
  ICML 2021, arXiv:2103.00020.
  Specs: `TorchLean/NN/Models/CLIP.lean`.
- Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi
  Zhou, Wei Li and Peter J. Liu (2020), "Exploring the Limits of Transfer Learning with a Unified
  Text-to-Text Transformer", JMLR 21(140).
  Specs: `TorchLean/NN/Models/T5.lean`.
- Ramachandran, Zoph and Le (2017), "Searching for Activation Functions", arXiv:1710.05941.
  Specs: `TorchLean/Tensor/Layers/Activation.lean`.
- Ramsauer et al. (2020), "Hopfield Networks is All You Need", arXiv:2008.02217.
  Specs: `TorchLean/NN/Models/Hopfield.lean`.
- Danilo Jimenez Rezende, Shakir Mohamed and Daan Wierstra (2014), "Stochastic Backpropagation and
  Approximate Inference in Deep Generative Models", ICML 2014, arXiv:1401.4082.
  Specs: `TorchLean/NN/Latent.lean`, `TorchLean/NN/Models/VAE.lean` and
  `TorchLean/NN/Models/VAE/Elbo.lean`.
- Ronneberger, Fischer and Brox (2015), "U-Net: Convolutional Networks for Biomedical Image
  Segmentation", MICCAI 2015, LNCS, pp. 234-241, doi:10.1007/978-3-319-24574-4_28, arXiv:1505.04597.
  Specs: `TorchLean/NN/Models/UNet.lean`.
- Rosenblatt (1958), "The perceptron: A probabilistic model for information storage and organization
  in the brain", Psychological Review 65(6), 386-408, doi:10.1037/h0042519.
  Specs: `TorchLean/NN/Models/Perceptron.lean`.
- Rosin (2011), "Multi-armed bandits with episode context", Annals of Mathematics and Artificial
  Intelligence 61(3), 203-230, doi:10.1007/s10472-011-9258-6.
  Specs: `TorchLean/NN/RL/Search.lean`.
- Rummery and Niranjan (1994), "On-line Q-learning using connectionist systems", Cambridge
  University Engineering Department, CUED/F-INFENG/TR 166.
  Specs: `TorchLean/NN/RL/Tabular.lean`.
- Russo, Van Roy, Kazerouni, Osband and Wen (2018), "A Tutorial on Thompson Sampling", Foundations
  and Trends in Machine Learning 11(1), 1-96, doi:10.1561/2200000070.
  Specs: `TorchLean/NN/RL/Bandits.lean` and `TorchLean/NN/RL/Bandits/Posterior.lean`.
- Salimans and Kingma (2016), "Weight Normalization: A Simple Reparameterization to Accelerate
  Training of Deep Neural Networks", arXiv:1602.07868.
  Specs: `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean`.
- Sandler, Howard, Zhu, Zhmoginov and Chen (2018), "MobileNetV2: Inverted Residuals and Linear
  Bottlenecks", CVPR 2018, arXiv:1801.04381.
  Specs: `TorchLean/NN/Models/MobileNet.lean`.
- Schaul, Quan, Antonoglou and Silver (2015), "Prioritized Experience Replay", ICLR 2016,
  arXiv:1511.05952.
  Specs: `TorchLean/NN/RL/Replay.lean`.
- Schulman et al. (2015), "High-Dimensional Continuous Control Using Generalized Advantage
  Estimation", ICLR 2016, arXiv:1506.02438.
  Specs: `TorchLean/NN/RL.lean`, `TorchLean/NN/RL/Numerics/Advantage.lean`,
  `TorchLean/NN/RL/Numerics/Intervals.lean`, `TorchLean/NN/RL/PPO/Collect.lean`,
  `TorchLean/NN/RL/PPO/Rollout.lean`, `TorchLean/NN/RL/PolicyGradient.lean`,
  `TorchLean/NN/RL/PolicyGradient/Autograd.lean` and `TorchLean/NN/Widget/RL/PPO.lean`.
- Schulman et al. (2015), "Trust Region Policy Optimization", ICML 2015, arXiv:1502.05477.
  Specs: `TorchLean/NN/RL/PolicyGradient.lean`.
- John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov (2017), "Proximal
  Policy Optimization Algorithms", arXiv:1707.06347.
  Specs: `TorchLean/NN/Models/PPO.lean`, `TorchLean/NN/RL/Boundary.lean`,
  `TorchLean/NN/RL/Numerics/Intervals.lean`, `TorchLean/NN/RL/Numerics/PPO.lean`,
  `TorchLean/NN/RL/PPO/ActorCritic.lean`, `TorchLean/NN/RL/PPO/Collect.lean`,
  `TorchLean/NN/RL/PPO/Rollout.lean`, `TorchLean/NN/RL/PPO/Training.lean`,
  `TorchLean/NN/RL/PolicyGradient.lean`, `TorchLean/NN/RL/PolicyGradient/Autograd.lean`,
  `TorchLean/NN/RL/PolicyGradient/Real.lean` and `TorchLean/NN/Widget/RL/PPO.lean`.
- Shah, Bikshandi, Zhang, Thakkar, Ramani and Dao (2024), "FlashAttention-3: Fast and Accurate
  Attention with Asynchrony and Low-precision", arXiv:2407.08608.
  Specs: `TorchLean/Tensor/Layers/Attention.lean`.
- Shalev-Shwartz, Shamir, Srebro and Sridharan (2010), "Learnability, Stability and Uniform
  Convergence", JMLR 11.
  Specs: `TorchLean/NN/LearningTheory/Stability.lean`.
- Shazeer, Mirhoseini, Maziarz, Davis, Le, Hinton and Dean (2017), "Outrageously Large Neural
  Networks: The Sparsely-Gated Mixture-of-Experts Layer", arXiv:1701.06538.
  Specs: `TorchLean/Tensor/Layers/MoE.lean`.
- Noam Shazeer (2020), "GLU Variants Improve Transformer", arXiv:2002.05202.
  Specs: `TorchLean/NN/Models/CausalTransformer.lean`, `TorchLean/NN/Models/T5.lean` and
  `TorchLean/NN/Models/Transformer.lean`.
- Shi, Zhang, Chang, Huang and Hsieh (2020), "Robustness Verification for Transformers", ICLR 2020,
  arXiv:2002.06622.
  Specs: `TorchLean/Verify/CROWN/Op/BackwardProduct.lean` and
  `TorchLean/Verify/CROWN/Op/ExecCROWN.lean`.
- Silver et al. (2017), "Mastering the game of Go without human knowledge", Nature 550, 354-359,
  doi:10.1038/nature24270.
  Specs: `TorchLean/NN/RL/Search/AlphaZero.lean`.
- Silver et al. (2018), "A general reinforcement learning algorithm that masters chess, shogi, and
  Go through self-play", Science 362(6419), 1140-1144, doi:10.1126/science.aar6404.
  Specs: `TorchLean/NN/RL/Search.lean` and `TorchLean/NN/RL/Search/AlphaZero.lean`.
- Simonyan and Zisserman (2015), "Very Deep Convolutional Networks for Large-Scale Image
  Recognition", ICLR 2015, arXiv:1409.1556.
  Specs: `TorchLean/NN/Models/CNN.lean`.
- Singh, Gehr, Püschel and Vechev (2019), "An Abstract Domain for Certifying Neural Networks", Proc.
  ACM Program. Lang. 3 (POPL), pp. 1-30, doi:10.1145/3290354.
  Specs: `TorchLean/Verify/CROWN/Activation.lean`.
- Jiaming Song, Chenlin Meng and Stefano Ermon (2021), "Denoising Diffusion Implicit Models", ICLR
  2021, arXiv:2010.02502.
  Specs: `TorchLean/NN/Models/Diffusion/ImageDDIM.lean`.
- Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon and Ben Poole
  (2021), "Score-Based Generative Modeling through Stochastic Differential Equations", ICLR 2021,
  arXiv:2011.13456.
  Specs: `TorchLean/NN/Models/Diffusion.lean`, `TorchLean/NN/Models/Diffusion/PFODE.lean` and
  `TorchLean/NN/Models/Diffusion/Samplers.lean`.
- Spitters and van der Weegen (2011), "Type classes for mathematics in type theory", Mathematical
  Structures in Computer Science 21(4), 795-825, doi:10.1017/S0960129511000119.
  Specs: `TorchLean/Tensor/Context.lean`.
- Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014), "Dropout: A Simple Way to
  Prevent Neural Networks from Overfitting", JMLR 15(56), 1929-1958.
  Specs: `TorchLean/Tensor/Layers/Dropout.lean`.
- Guy L. Steele Jr., Doug Lea and Christine H. Flood (2014), "Fast splittable pseudorandom number
  generators", OOPSLA 2014, pp. 453-472, doi:10.1145/2660193.2660195.
  Specs: `TorchLean/Tensor/Random.lean`.
- Su, Lu, Pan, Murtadha, Wen and Liu (2021), "RoFormer: Enhanced Transformer with Rotary Position
  Embedding", arXiv:2104.09864.
  Specs: `TorchLean/NN/Layer/RoPE.lean`, `TorchLean/NN/Models/CausalTransformer.lean` and
  `TorchLean/Tensor/Layers/PositionalEncoding.lean`.
- Sutskever, Martens, Dahl and Hinton (2013), "On the importance of initialization and momentum in
  deep learning", ICML 2013, PMLR 28(3), pp. 1139-1147.
  Specs: `TorchLean/NN/Optimizer/Update.lean`.
- Ilya Sutskever, Oriol Vinyals and Quoc V. Le (2014), "Sequence to Sequence Learning with Neural
  Networks", NIPS 2014, arXiv:1409.3215.
  Specs: `TorchLean/NN/Models/Recurrent/Stack.lean`.
- Sutton (1988), "Learning to Predict by the Methods of Temporal Differences", Machine Learning
  3(1), 9-44, doi:10.1023/A:1022633531479.
  Specs: `TorchLean/NN/RL.lean` and `TorchLean/NN/RL/Tabular.lean`.
- Sutton (1996), "Generalization in Reinforcement Learning: Successful Examples Using Sparse Coarse
  Coding", NIPS 1995, pp. 1038-1044.
  Specs: `TorchLean/NN/RL/Tabular.lean`.
- Szegedy et al. (2014), "Intriguing properties of neural networks", ICLR 2014.
  Specs: `TorchLean/NN/Robustness.lean`.
- Tan and Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
  ICML 2019, arXiv:1905.11946.
  Specs: `TorchLean/NN/Models/MobileNet.lean`.
- Tanaka and Yatabe (2026), "Learn and Verify: A Framework for Rigorous Verification of
  Physics-Informed Neural Networks", arXiv:2601.19818.
  Specs: `TorchLean/Verify/ODE.lean`.
- Thompson (1933), "On the Likelihood that One Unknown Probability Exceeds Another in View of the
  Evidence of Two Samples", Biometrika 25(3-4), 285-294, doi:10.2307/2332286.
  Specs: `TorchLean/NN/RL/Bandits.lean`.
- Tibshirani (1996), "Regression Shrinkage and Selection via the Lasso", Journal of the Royal
  Statistical Society, Series B 58(1), 267-288, doi:10.1111/j.2517-6161.1996.tb02080.x.
  Specs: `TorchLean/NN/Models/LinearRegression.lean`.
- Hugo Touvron et al. (2023), "LLaMA: Open and Efficient Foundation Language Models",
  arXiv:2302.13971.
  Specs: `TorchLean/NN/Models/CausalTransformer.lean`.
- Towers, Kwiatkowski, Terry et al. (2024), "Gymnasium: A Standard Interface for Reinforcement
  Learning Environments", arXiv:2407.17032.
  Specs: `TorchLean/NN/RL/Boundary.lean`.
- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz
  Kaiser and Illia Polosukhin (2017), "Attention Is All You Need", NIPS 2017, arXiv:1706.03762.
  Specs: `TorchLean/NN/Attention/CausalMask.lean`, `TorchLean/NN/Models/BERT.lean`,
  `TorchLean/NN/Models/Transformer.lean`, `TorchLean/Tensor/Layers/Attention.lean`,
  `TorchLean/Tensor/Layers/PositionalEncoding.lean` and
  `TorchLean/Verify/RuntimeApprox/NF/Attention.lean`.
- Veličković, Cucurull, Casanova, Romero, Liò and Bengio (2018), "Graph Attention Networks", ICLR
  2018, arXiv:1710.10903.
  Specs: `TorchLean/NN/Models/GAT.lean`.
- Vyas et al. (2024), "SOAP: Improving and Stabilizing Shampoo using Adam", arXiv:2409.11321.
  Specs: `TorchLean/NN/Optimizer/SOAP.lean`.
- Wang, Zhang, Xu, Lin, Jana, Hsieh and Kolter (2021), "Beta-CROWN: Efficient Bound Propagation with
  Per-neuron Split Constraints for Complete and Incomplete Neural Network Robustness Verification",
  NeurIPS 2021, arXiv:2103.06624.
  Specs: `TorchLean/Verify/Certificate/AbCROWNLeaf.lean`.
- Watkins and Dayan (1992), "Q-learning", Machine Learning 8(3-4), 279-292, doi:10.1007/BF00992698.
  Specs: `TorchLean/NN/RL.lean` and `TorchLean/NN/RL/Tabular.lean`.
- Williams (1992), "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement
  Learning", Machine Learning 8(3-4), 229-256, doi:10.1023/A:1022672621406.
  Specs: `TorchLean/NN/RL/Bandits.lean`, `TorchLean/NN/RL/PolicyGradient.lean`,
  `TorchLean/NN/RL/PolicyGradient/Autograd.lean` and `TorchLean/NN/RL/PolicyGradient/Real.lean`.
- Wong and Kolter (2018), "Provable Defenses against Adversarial Examples via the Convex Outer
  Adversarial Polytope", ICML 2018.
  Specs: `TorchLean/NN/Robustness.lean`.
- Wu and He (2018), "Group Normalization", arXiv:1803.08494.
  Specs: `TorchLean/Tensor/Layers/Normalization.lean`,
  `TorchLean/Tensor/Layers/Normalization/GroupNorm.lean` and
  `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean`.
- Xie, Gao, Wang and Xue (2024), "Revealing Floating-Point Accumulation Orders in Software/Hardware
  Implementations", arXiv:2411.00442.
  Specs: `TorchLean/Tensor/Reduce/Schedule.lean`, `TorchLean/Verify/Reveal/Basic.lean`,
  `TorchLean/Verify/Reveal/Binary.lean`, `TorchLean/Verify/Reveal/Bound.lean` and
  `TorchLean/Verify/Reveal/Probe.lean`.
- Xu, Shi, Zhang, Wang, Chang, Huang, Kailkhura, Lin and Hsieh (2020), "Automatic Perturbation
  Analysis for Scalable Certified Robustness and Beyond", NeurIPS 2020, arXiv:2002.12920.
  Specs: `TorchLean/NN/IR/Record.lean`, `TorchLean/Verify/CROWN.lean`,
  `TorchLean/Verify/CROWN/FlatBox/Affine.lean`, `TorchLean/Verify/CROWN/FlatBox/Backward.lean`,
  `TorchLean/Verify/CROWN/Graph.lean`, `TorchLean/Verify/CROWN/MLP.lean`,
  `TorchLean/Verify/CROWN/Op/Backward.lean`, `TorchLean/Verify/CROWN/Op/ExecCROWN.lean`,
  `TorchLean/Verify/Certificate/CROWNQuery.lean` and `TorchLean/Verify/Lyapunov.lean`.
- Xu, Zhang, Wang, Wang, Jana, Lin and Hsieh (2021), "Fast and Complete: Enabling Complete Neural
  Network Verification with Rapid and Massively Parallel Incomplete Verifiers", ICLR 2021,
  arXiv:2011.13824.
  Specs: `TorchLean/Verify/CROWN/FlatBox/Affine.lean`, `TorchLean/Verify/CROWN/Op/Alpha.lean`,
  `TorchLean/Verify/CROWN/Op/ExecCROWN.lean`, `TorchLean/Verify/Certificate/CROWNNode.lean` and
  `TorchLean/Verify/Certificate/CROWNQuery.lean`.
- Yarotsky (2017), "Error bounds for approximations with deep ReLU networks", Neural Networks 94.
  Specs: `TorchLean/NN/UniversalApproximation.lean`.
- Zeiler (2012), "ADADELTA: An Adaptive Learning Rate Method", arXiv:1212.5701.
  Specs: `TorchLean/NN/Optimizer/Update.lean`.
- Zhang, Weng, Chen, Hsieh and Daniel (2018), "Efficient Neural Network Robustness Certification
  with General Activation Functions", NeurIPS 2018, arXiv:1811.00866.
  Specs: `TorchLean/NN/IR/Record.lean`, `TorchLean/Verify/CROWN.lean`,
  `TorchLean/Verify/CROWN/Activation.lean`, `TorchLean/Verify/CROWN/FlatBox/Affine.lean`,
  `TorchLean/Verify/CROWN/Graph.lean`, `TorchLean/Verify/CROWN/MLP.lean`,
  `TorchLean/Verify/CROWN/Op/ExecCROWN.lean` and `TorchLean/Verify/Lyapunov.lean`.
- Zhang and Sennrich (2019), "Root Mean Square Layer Normalization", NeurIPS 2019, arXiv:1910.07467.
  Specs: `TorchLean/NN/Models/Transformer.lean`, `TorchLean/Tensor/Layers/Normalization.lean`,
  `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean` and
  `TorchLean/Verify/RuntimeApprox/NF/Normalization.lean`.
- Zhao, Zhang, Chen, Wang, Anandkumar and Tian (2024), "GaLore: Memory-Efficient LLM Training by
  Gradient Low-Rank Projection", ICML 2024, arXiv:2403.03507.
  Specs: `TorchLean/NN/Optimizer/Update.lean`.
- Zou and Hastie (2005), "Regularization and Variable Selection via the Elastic Net", Journal of the
  Royal Statistical Society, Series B 67(2), 301-320, doi:10.1111/j.1467-9868.2005.00503.x.
  Specs: `TorchLean/NN/Models/LinearRegression.lean`.

## Books

- Bellman (1957), Dynamic Programming, Princeton University Press.
  Specs: `TorchLean/NN/RL/MDP.lean`.
- Bertsekas, Dynamic Programming and Optimal Control, Vol. I, Athena Scientific.
  Specs: `TorchLean/NN/FinsetSup.lean`.
- Bertsekas (2012), Dynamic Programming and Optimal Control, Vol. II, 4th ed., Athena Scientific.
  Specs: `TorchLean/NN/RL/MDP/Bellman.lean`.
- Bishop (2006), Pattern Recognition and Machine Learning, Springer, doi:10.1007/978-0-387-45528-0.
  Specs: `TorchLean/NN/Models/GMM.lean`, `TorchLean/NN/Models/LogisticRegression.lean`,
  `TorchLean/NN/Models/PCA.lean` and `TorchLean/NN/Models/Perceptron.lean`.
- de Boor (1978), A Practical Guide to Splines, Applied Mathematical Sciences, Springer,
  doi:10.1007/978-1-4612-6333-3.
  Specs: `TorchLean/NN/Models/KAN.lean`.
- Boyd and Vandenberghe (2004), Convex Optimization, Cambridge University Press.
  Specs: `TorchLean/NN/Optimizer/GD/StrongConvexity.lean`.
- Dwork and Roth (2014), The Algorithmic Foundations of Differential Privacy, Foundations and Trends
  in Theoretical Computer Science.
  Specs: `TorchLean/NN/LearningTheory/DifferentialPrivacy.lean`.
- Gene H. Golub and Charles F. Van Loan (2013), Matrix Computations, 4th ed., Johns Hopkins
  University Press, ISBN 978-1-4214-0794-4.
  Specs: `TorchLean/Tensor/Factorization.lean`.
- Andreas Griewank and Andrea Walther (2008), Evaluating Derivatives: Principles and Techniques of
  Algorithmic Differentiation, 2nd ed., SIAM, doi:10.1137/1.9780898717761.
  Specs: `TorchLean/NN/Tape/AdjointOp.lean` and `TorchLean/Verify/RuntimeApprox/NF/Softmax.lean`.
- E. Hairer, S. P. Nørsett and G. Wanner (1993), Solving Ordinary Differential Equations I, Springer
  Series in Computational Mathematics, doi:10.1007/978-3-540-78862-1.
  Specs: `TorchLean/NN/Models/Diffusion/Samplers.lean`.
- Higham (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM,
  doi:10.1137/1.9780898718027.
  Specs: `TorchLean/Verify/Floats/IEEE754/Expressions.lean`,
  `TorchLean/Verify/Floats/IEEE754/Reductions.lean`,
  `TorchLean/Verify/RuntimeApprox/NF/Attention.lean`,
  `TorchLean/Verify/RuntimeApprox/NF/Normalization.lean`,
  `TorchLean/Verify/RuntimeApprox/OptimizerContract.lean`,
  `TorchLean/Verify/UniversalApproximation/BinaryMLP.lean` and
  `TorchLean/Verify/UniversalApproximation/BinaryMLP/Error.lean`.
- Howard (1960), Dynamic Programming and Markov Processes, MIT Press.
  Specs: `TorchLean/NN/RL/MDP.lean`.
- Meyer (1997), Object-Oriented Software Construction, 2nd ed., Prentice Hall.
  Specs: `TorchLean/NN/RL/Boundary.lean`.
- Moore, Kearfott and Cloud (2009), Introduction to Interval Analysis, SIAM,
  doi:10.1137/1.9780898717716.
  Specs: `TorchLean/Tensor/Numeric/Enclosure.lean` and `TorchLean/Verify/Numeric/Interval.lean`.
- NIST Digital Library of Mathematical Functions (DLMF), https://dlmf.nist.gov/.
  Specs: `TorchLean/Tensor/Erf.lean`, `TorchLean/Tensor/Special/Bessel.lean`,
  `TorchLean/Tensor/Special/Gamma.lean`, `TorchLean/Tensor/Special/GammaCDF.lean`,
  `TorchLean/Tensor/Special/Hurwitz.lean` and `TorchLean/Tensor/Special/Zeta.lean`.
- Petersen and Pedersen, The Matrix Cookbook.
  Specs: `TorchLean/NN/Softmax/FDeriv.lean`.
- Puterman (1994), Markov Decision Processes: Discrete Stochastic Dynamic Programming, Wiley,
  doi:10.1002/9780470316887.
  Specs: `TorchLean/NN/FinsetSup.lean`, `TorchLean/NN/RL/MDP.lean`,
  `TorchLean/NN/RL/MDP/Bellman.lean` and `TorchLean/NN/RL/PPO/ActorCritic.lean`.
- Shalev-Shwartz and Ben-David (2014), Understanding Machine Learning: From Theory to Algorithms,
  Cambridge University Press.
  Specs: `TorchLean/NN/LearningTheory/Stability.lean`.
- Sutton and Barto (2018), Reinforcement Learning: An Introduction, 2nd ed., MIT Press,
  http://incompleteideas.net/book/the-book-2nd.html.
  Specs: `TorchLean/NN/RL.lean`, `TorchLean/NN/RL/Bandits.lean`, `TorchLean/NN/RL/Boundary.lean`,
  `TorchLean/NN/RL/Environment.lean`, `TorchLean/NN/RL/Eval.lean`, `TorchLean/NN/RL/MDP.lean`,
  `TorchLean/NN/RL/MDP/Bellman.lean`, `TorchLean/NN/RL/Numerics/Advantage.lean`,
  `TorchLean/NN/RL/Numerics/Intervals.lean`, `TorchLean/NN/RL/Numerics/Returns.lean`,
  `TorchLean/NN/RL/PPO/ActorCritic.lean`, `TorchLean/NN/RL/PolicyGradient.lean`,
  `TorchLean/NN/RL/PolicyGradient/Autograd.lean`, `TorchLean/NN/RL/Tabular.lean` and
  `TorchLean/Verify/RuntimeApprox/RL/Backup.lean`.
- Vapnik (1995), The Nature of Statistical Learning Theory, Springer, doi:10.1007/978-1-4757-2440-0.
  Specs: `TorchLean/NN/Models/SVM.lean`.

## Software and documentation

- alpha-beta-CROWN verifier, https://github.com/Verified-Intelligence/alpha-beta-CROWN.
  Specs: `TorchLean/Verify/Certificate/AbCROWNLeaf.lean`.
- CPython 3.12 source, Objects/floatobject.c.
  Specs: `TorchLean/Tensor/Op/Pointwise.lean`.
- einops v0.8.2, https://github.com/arogozhnikov/einops, at commit
  8e911db71f2e693a0c434b041180388c685ed06f.
  Specs: `TorchLean/Tensor/Einops/Check/Einsum.lean`,
  `TorchLean/Tensor/Einops/Lowering/Einsum.lean`, `TorchLean/Tensor/Einops/Syntax/Lexer.lean` and
  `TorchLean/Tensor/Shape/Coord.lean`.
- ExBLAS, reproducible BLAS kernels, https://github.com/riakymch/exblas.
  Specs: `TorchLean/Verify/Floats/IEEE754/Reductions.lean`.
- glibc source, sysdeps/ieee754/flt-32/s_nextafterf.c.
  Specs: `TorchLean/Tensor/ConfiguredBinary.lean`.
- Graphviz, the DOT language, https://graphviz.org/doc/info/lang.html.
  Specs: `TorchLean/NN/IR/Pretty.lean`.
- Gymnasium documentation (Farama Foundation), https://gymnasium.farama.org/, and the Gymnasium
  v1.0.0 source.
  Specs: `TorchLean/NN/RL/Boundary.lean`, `TorchLean/NN/RL/Boundary/Json.lean`,
  `TorchLean/NN/RL/Environment.lean`, `TorchLean/NN/RL/Environment/Safety.lean`,
  `TorchLean/NN/RL/Eval.lean`, `TorchLean/NN/RL/Gymnasium/Client.lean`,
  `TorchLean/NN/RL/Gymnasium/Session.lean`, `TorchLean/NN/RL/MDP.lean`,
  `TorchLean/NN/RL/PPO/ActorCritic.lean`, `TorchLean/NN/RL/PPO/Collect.lean` and
  `TorchLean/NN/RL/Session.lean`.
- Hugging Face Transformers source, src/transformers/models/mixtral/modeling_mixtral.py (main,
  unpinned).
  Specs: `TorchLean/Tensor/Layers/MoE.lean`.
- Hugging Face Transformers source, src/transformers/models/t5/modeling_t5.py (unpinned).
  Specs: `TorchLean/NN/Models/T5.lean`.
- JAX documentation, the jax.lax module, https://docs.jax.dev/en/latest/jax.lax.html (unpinned), and
  the JAX 0.11.1 docstrings of jax.lax.linalg and jax.lax.igamma_grad_a.
  Specs: `TorchLean/Tensor/ComplexFn.lean`, `TorchLean/Tensor/Elementwise.lean`,
  `TorchLean/Tensor/Factorization/Decomposition.lean`, `TorchLean/Tensor/Special/Fn.lean` and
  `TorchLean/Tensor/Special/Gamma.lean`.
- Lean 4.37.0 source: src/Init/Data/Float/Float.lean, src/Init/Data/Float/Float32.lean,
  src/include/lean/lean.h and src/runtime/object.cpp.
  Specs: `TorchLean/Tensor/FromFloat.lean`, `TorchLean/Tensor/Numeric/InverseTrig.lean`,
  `TorchLean/Tensor/Numeric/Quotient.lean` and `TorchLean/Tensor/Numeric/Widening.lean`.
- Mathlib at commit 56a005855ea17e0b0958f73ec801ae140b0a1679.
  Specs: `TorchLean/NN/RL/MDP.lean`, `TorchLean/NN/RL/MDP/Bellman.lean` and
  `TorchLean/Tensor/Numeric/InverseTrig/Real.lean`.
- Mathlib documentation, https://leanprover-community.github.io/mathlib4_docs/ (unpinned).
  Specs: `TorchLean/NN/FinsetSup.lean`.
- micrograd, by Andrej Karpathy, https://github.com/karpathy/micrograd.
  Specs: `TorchLean/NN/Tape/CPU.lean`.
- NumPy documentation, the .npy format,
  https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html (unpinned).
  Specs: `TorchLean/NN/Data/NPY.lean`.
- NVIDIA CUDA C Programming Guide, https://docs.nvidia.com/cuda/cuda-c-programming-guide/.
  Specs: `TorchLean/Verify/LibTorch/TreeSum.lean`.
- NVIDIA NVRTC documentation, https://docs.nvidia.com/cuda/nvrtc/index.html, and the CUDA Math API,
  https://docs.nvidia.com/cuda/cuda-math-api/index.html.
  Specs: `TorchLean/CUDA/Kernel/Emit.lean`.
- openai/gpt-2 source, https://github.com/openai/gpt-2, src/model.py.
  Specs: `TorchLean/NN/Models/CausalTransformer.lean` and
  `TorchLean/NN/Models/CausalTransformer/LanguageModel.lean`.
- OpenAI Spinning Up documentation, Soft Actor-Critic,
  https://spinningup.openai.com/en/latest/algorithms/sac.html (unpinned).
  Specs: `TorchLean/NN/RL/OffPolicy/Autograd.lean`.
- ProofWidgets4, https://github.com/leanprover-community/ProofWidgets4.
  Specs: `TorchLean/NN/Widget/UI.lean`.
- PyTorch 2.8 documentation, https://docs.pytorch.org/docs/2.8/, and the PyTorch v2.8.0 source.
  Specs: `TorchLean/NN/IR/Pointwise.lean`, `TorchLean/NN/Loss.lean`,
  `TorchLean/NN/Models/Autoencoder.lean`,
  `TorchLean/NN/Models/CausalTransformer/LanguageModel.lean`,
  `TorchLean/NN/Models/Diffusion/Loss.lean`, `TorchLean/NN/Models/LinearRegression.lean`,
  `TorchLean/NN/Models/LogisticRegression.lean`, `TorchLean/NN/Models/MLP.lean`,
  `TorchLean/NN/Models/Recurrent.lean`, `TorchLean/NN/Models/Recurrent/Stack.lean`,
  `TorchLean/NN/Models/SVM.lean`, `TorchLean/NN/Models/Transformer.lean`,
  `TorchLean/NN/Models/ViT.lean`, `TorchLean/NN/Optimizer/Config.lean`,
  `TorchLean/NN/Optimizer/Constructor.lean`, `TorchLean/NN/Optimizer/Update.lean`,
  `TorchLean/NN/RL/Eval.lean`, `TorchLean/NN/RL/PolicyGradient/Autograd.lean`,
  `TorchLean/NN/Tape/AdjointOp.lean`, `TorchLean/NN/VJPOp.lean`, `TorchLean/Tensor/ArgMax.lean`,
  `TorchLean/Tensor/ConfiguredBinary.lean`, `TorchLean/Tensor/Context.lean`,
  `TorchLean/Tensor/Contract.lean`, `TorchLean/Tensor/Cumulative.lean`,
  `TorchLean/Tensor/Elementwise.lean`, `TorchLean/Tensor/Factorization.lean`,
  `TorchLean/Tensor/Layers/Activation.lean`, `TorchLean/Tensor/Layers/Attention.lean`,
  `TorchLean/Tensor/Layers/Conv.lean`, `TorchLean/Tensor/Layers/Conv/Window.lean`,
  `TorchLean/Tensor/Layers/Dropout.lean`, `TorchLean/Tensor/Layers/Embedding.lean`,
  `TorchLean/Tensor/Layers/GRU.lean`, `TorchLean/Tensor/Layers/LSTM.lean`,
  `TorchLean/Tensor/Layers/Linear.lean`, `TorchLean/Tensor/Layers/Loss.lean`,
  `TorchLean/Tensor/Layers/Loss/Axis.lean`, `TorchLean/Tensor/Layers/MoE.lean`,
  `TorchLean/Tensor/Layers/Normalization.lean`,
  `TorchLean/Tensor/Layers/Normalization/GroupNorm.lean`,
  `TorchLean/Tensor/Layers/Normalization/LayerNorm.lean`, `TorchLean/Tensor/Layers/Pooling.lean`,
  `TorchLean/Tensor/Layers/RNN.lean`, `TorchLean/Tensor/Layers/RealFFT.lean`,
  `TorchLean/Tensor/Layers/Softmax.lean`, `TorchLean/Tensor/LinearAlgebra/Algorithms.lean`,
  `TorchLean/Tensor/Movement.lean`, `TorchLean/Tensor/Numeric.lean`,
  `TorchLean/Tensor/Op/Pointwise.lean`, `TorchLean/Tensor/Op/Rule.lean`,
  `TorchLean/Tensor/Op/Table.lean`, `TorchLean/Tensor/Op/Table/Elementwise.lean`,
  `TorchLean/Tensor/Reduce.lean`, `TorchLean/Tensor/Reduce/Backward.lean`,
  `TorchLean/Tensor/Scatter.lean`, `TorchLean/Tensor/Shape.lean`, `TorchLean/Tensor/Sort.lean`,
  `TorchLean/Tensor/Statistics.lean`, `TorchLean/Tensor/Window.lean`, `TorchLean/Tensor/Word.lean`,
  `TorchLean/Verify/CROWN/FlatBox/Conv.lean`, `TorchLean/Verify/CROWN/Op.lean`,
  `TorchLean/Verify/LibTorch/Contract.lean` and `TorchLean/Verify/Numeric/ApproxEq.lean`.
- PyTorch 2.13 documentation, https://docs.pytorch.org/docs/2.13/.
  Specs: `TorchLean/Tensor/ConfiguredBinary/Frexp.lean`, `TorchLean/Tensor/Elementwise.lean`,
  `TorchLean/Tensor/Erf.lean`, `TorchLean/Tensor/Factorization/Correctness.lean`,
  `TorchLean/Tensor/Factorization/Decomposition.lean`, `TorchLean/Tensor/Numeric/Frexp.lean`,
  `TorchLean/Tensor/Op/Table.lean`, `TorchLean/Tensor/Special/Bessel.lean`,
  `TorchLean/Tensor/Special/Fn.lean`, `TorchLean/Tensor/Special/Gamma.lean` and
  `TorchLean/Tensor/Special/Zeta.lean`.
- PyTorch documentation, https://docs.pytorch.org/docs/stable/ (unpinned).
  Specs: `TorchLean/NN/Attention/CausalMask.lean`, `TorchLean/NN/Builder/Attention.lean`,
  `TorchLean/NN/FDeriv.lean`, `TorchLean/NN/FDeriv/MLP.lean`, `TorchLean/NN/FDeriv/Params.lean`,
  `TorchLean/NN/Gradients/Activation.lean`, `TorchLean/NN/Gradients/Linear.lean`,
  `TorchLean/NN/Init.lean`, `TorchLean/NN/Init/Scheme.lean`, `TorchLean/NN/Layer.lean`,
  `TorchLean/NN/Layer/Recurrent.lean`, `TorchLean/NN/Lipschitz/TensorNorm.lean`,
  `TorchLean/NN/Norm/LayerNorm.lean`, `TorchLean/NN/NormalCDF.lean`, `TorchLean/NN/Optimizer.lean`,
  `TorchLean/NN/PyTorch/Export.lean`, `TorchLean/NN/Softmax/FDeriv.lean`,
  `TorchLean/NN/Softmax/Log.lean`, `TorchLean/NN/Tape/CPU.lean`, `TorchLean/NN/Tape/Graph.lean`,
  `TorchLean/NN/Tape/Lowering.lean`, `TorchLean/NN/Tape/RealGraph/FDeriv.lean`,
  `TorchLean/NN/Trainer/Scheduler.lean`, `TorchLean/NN/Vec.lean`,
  `TorchLean/Verify/Robustness/MLP.lean`, `TorchLean/Verify/RuntimeApprox/NF/Attention.lean` and
  `TorchLean/Verify/RuntimeApprox/NF/Softmax.lean`.
- PyTorch Geometric documentation, https://pytorch-geometric.readthedocs.io/en/latest/ (unpinned),
  and PyTorch Geometric 2.6.
  Specs: `TorchLean/NN/Models/GAT.lean` and `TorchLean/NN/Models/GCN.lean`.
- ReproBLAS, binned reproducible BLAS, https://bebop.cs.berkeley.edu/reproblas/.
  Specs: `TorchLean/Verify/Floats/IEEE754/Reductions.lean`.
- scikit-learn 1.9.1, its user guide, API reference and source. Two specs cite version 1.9.
  Specs: `TorchLean/NN/Models/DecisionTree.lean`, `TorchLean/NN/Models/GMM.lean`,
  `TorchLean/NN/Models/GradientBoostedTrees.lean`, `TorchLean/NN/Models/KMeans.lean`,
  `TorchLean/NN/Models/KNN.lean`, `TorchLean/NN/Models/LinearRegression.lean`,
  `TorchLean/NN/Models/NaiveBayes.lean`, `TorchLean/NN/Models/PCA.lean`,
  `TorchLean/NN/Models/Perceptron.lean`, `TorchLean/NN/Models/RandomForest.lean` and
  `TorchLean/NN/Models/SVM.lean`.
- splitmix.c, by Sebastiano Vigna (2015), https://prng.di.unimi.it/splitmix.c.
  Specs: `TorchLean/Tensor/Random.lean`.
- Stable-Baselines3 documentation, the `A2C` module,
  https://stable-baselines3.readthedocs.io/en/master/modules/a2c.html (unpinned).
  Specs: `TorchLean/NN/RL/PolicyGradient/Autograd.lean`.
- Stable-Baselines3 documentation, the `DQN` module,
  https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html (unpinned).
  Specs: `TorchLean/NN/RL/DQN/Agent.lean`.
- Stable-Baselines3 documentation, the `TD3` and `SAC` modules,
  https://stable-baselines3.readthedocs.io/en/master/modules/td3.html and
  https://stable-baselines3.readthedocs.io/en/master/modules/sac.html (unpinned).
  Specs: `TorchLean/NN/Models/ContinuousControl.lean`, `TorchLean/NN/RL/OffPolicy.lean` and
  `TorchLean/NN/RL/OffPolicy/Autograd.lean`.
- StableHLO, the CHLO dialect (chlo.next_after).
  Specs: `TorchLean/Tensor/ConfiguredBinary.lean`.
- state-spaces/mamba source, https://github.com/state-spaces/mamba,
  mamba_ssm/modules/mamba_simple.py.
  Specs: `TorchLean/NN/Models/Mamba.lean` and `TorchLean/NN/Models/Mamba/Recurrence.lean`.
- TorchRL documentation, https://docs.pytorch.org/rl/.
  Specs: `TorchLean/NN/RL.lean`, `TorchLean/NN/RL/Environment.lean` and `TorchLean/NN/RL/MDP.lean`.
- ValidSDP, `libvalidsdp/fsum.v`, https://github.com/validsdp/validsdp.
  Specs: `TorchLean/Tensor/Reduce/Schedule.lean` and `TorchLean/Verify/Reveal/Bound.lean`.
- XLA operation semantics, ConvGeneralDilated.
  Specs: `TorchLean/Tensor/Window.lean`.

## Related work

The guide's Related Work page,
`home_page/blueprint/TorchLeanBlueprint/Guide/Ch6_Conclusion/RelatedWork.lean`, cites these papers
through the entries of `home_page/blueprint/TorchLeanBlueprint/Bib.lean`.

- Martín Abadi and Gordon D. Plotkin (2020), "A Simple Differentiable Programming Language", Proc.
  ACM Program. Lang. 4 (POPL), pp. 1-28, doi:10.1145/3371106.
- Jason Ansel et al. (2024), "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode
  Transformation and Graph Compilation", ASPLOS 2024, pp. 929-947, doi:10.1145/3620665.3640366.
- Andrew Appel and Ariel Kellison (2024), "VCFloat2: Floating-Point Error Analysis in Coq", CPP
  2024, pp. 14-29, doi:10.1145/3636501.3636953.
- Sylvie Boldo, Jacques-Henri Jourdan, Xavier Leroy and Guillaume Melquiond (2015), "Verified
  Compilation of Floating-Point Computations", Journal of Automated Reasoning 54(2), 135-163,
  doi:10.1007/s10817-014-9317-x.
- Jérôme Bolte and Edouard Pauwels (2020), "A Mathematical Model for Automatic Differentiation in
  Machine Learning", NeurIPS 2020, arXiv:2006.02080.
- Aloïs Brunel, Damiano Mazza and Michele Pagani (2020), "Backpropagation in the Simply Typed
  Lambda-Calculus with Linear Negation", Proc. ACM Program. Lang. 4 (POPL), pp. 1-27,
  doi:10.1145/3371132.
- Rudy Bunel, Jingyue Lu, Ilker Turkaslan, Philip H. S. Torr, Pushmeet Kohli and M. Pawan Kumar
  (2019), "Branch and Bound for Piecewise Linear Neural Network Verification", arXiv:1909.06588.
- Tianqi Chen et al. (2018), "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning",
  OSDI 2018, pp. 578-594, https://www.usenix.org/conference/osdi18/presentation/chen.
- Eva Darulova, Anastasiia Izycheva, Fariha Nasir, Fabian Ritter, Heiko Becker and Robert Bastian
  (2018), "Daisy - Framework for Analysis and Optimization of Numerical Programs (Tool Paper)",
  TACAS 2018, LNCS, pp. 270-287, doi:10.1007/978-3-319-89960-2_15.
- Marc Daumas and Guillaume Melquiond (2010), "Certification of Bounds on Expressions Involving
  Rounded Operators", ACM Transactions on Mathematical Software 37(1), 1-20,
  doi:10.1145/1644001.1644003.
- Leonardo de Moura and Sebastian Ullrich (2021), "The Lean 4 Theorem Prover and Programming
  Language", CADE 2021, LNCS, https://lean-lang.org/papers/lean4.pdf.
- Remi Desmartin, Omri Isac, Grant Passmore, Kathrin Stark, Ekaterina Komendantskaya and Guy Katz
  (2023), "Towards a Certified Proof Checker for Deep Neural Network Verification", LOPSTR 2023,
  LNCS, pp. 198-209, doi:10.1007/978-3-031-45784-5_13.
- Roy Frostig, Matthew James Johnson and Chris Leary (2018), "Compiling Machine Learning Programs
  via High-Level Tracing", SysML 2018, https://mlsys.org/Conferences/doc/2018/146.pdf.
- Timon Gehr, Matthew Mirman, Dana Drachsler-Cohen, Petar Tsankov, Swarat Chaudhuri and Martin
  Vechev (2018), "AI2: Safety and Robustness Certification of Neural Networks with Abstract
  Interpretation", IEEE S&P 2018, pp. 3-18, doi:10.1109/SP.2018.00058.
- Qianyu Guo et al. (2020), "Audee: Automated Testing for Deep Learning Frameworks", ASE 2020, pp.
  486-498, doi:10.1145/3324884.3416571.
- John Harrison (1999), "A Machine-Checked Theory of Floating Point Arithmetic", TPHOLs 1999, LNCS,
  pp. 113-130, doi:10.1007/3-540-48256-3_9.
- Troels Henriksen, Niels G. W. Serup, Martin Elsman, Fritz Henglein and Cosmin E. Oancea (2017),
  "Futhark: Purely Functional GPU-Programming with Nested Parallelism and In-Place Array Updates",
  PLDI 2017, pp. 556-571, doi:10.1145/3062341.3062354.
- Mathieu Huot, Sam Staton and Matthijs Vákár (2020), "Correctness of Automatic Differentiation via
  Diffeologies and Categorical Gluing", FoSSaCS 2020, LNCS, pp. 319-338,
  doi:10.1007/978-3-030-45231-5_17.
- Omri Isac, Clark Barrett, Min Zhang and Guy Katz (2022), "Neural Network Verification with Proof
  Production", FMCAD 2022, arXiv:2206.00512.
- Kai Jia and Martin Rinard (2021), "Exploiting Verified Neural Networks via Floating Point
  Numerical Error", SAS 2021, LNCS, pp. 191-205, doi:10.1007/978-3-030-88806-0_9,
  arXiv:2003.03021.
- Guy Katz, Clark Barrett, David L. Dill, Kyle Julian and Mykel J. Kochenderfer (2017), "Reluplex:
  An Efficient SMT Solver for Verifying Deep Neural Networks", CAV 2017, LNCS, pp. 97-117,
  doi:10.1007/978-3-319-63387-9_5.
- Guy Katz et al. (2019), "The Marabou Framework for Verification and Analysis of Deep Neural
  Networks", CAV 2019, LNCS, pp. 443-452, doi:10.1007/978-3-030-25540-4_26.
- Ariel E. Kellison, Andrew W. Appel, Mohit Tekriwal and David Bindel (2023), "LAProof: A Library of
  Formal Proofs of Accuracy and Correctness for Linear Algebra Programs", ARITH 2023, pp. 36-43,
  doi:10.1109/ARITH58626.2023.00021.
- Ariel E. Kellison and Justin Hsu (2024), "Numerical Fuzz: A Type System for Rounding Error
  Analysis", Proc. ACM Program. Lang. 8 (PLDI), pp. 1954-1978, doi:10.1145/3656456.
- Fredrik Kjolstad, Shoaib Kamil, Stephen Chou, David Lugato and Saman Amarasinghe (2017), "The
  Tensor Algebra Compiler", Proc. ACM Program. Lang. 1 (OOPSLA), pp. 1-29, doi:10.1145/3133901.
- Faustyna Krawiec, Simon Peyton Jones, Neel Krishnaswami, Tom Ellis, Richard A. Eisenberg and
  Andrew Fitzgibbon (2022), "Provably Correct, Asymptotically Efficient, Higher-Order Reverse-Mode
  Automatic Differentiation", Proc. ACM Program. Lang. 6 (POPL), pp. 1-30, doi:10.1145/3498710.
- Ramana Kumar, Magnus O. Myreen, Michael Norrish and Scott Owens (2014), "CakeML: A Verified
  Implementation of ML", POPL 2014, pp. 179-191, doi:10.1145/2535838.2535841.
- Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques Pienaar, River
  Riddle, Tatiana Shpeisman, Nicolas Vasilache and Oleksandr Zinenko (2021), "MLIR: Scaling
  Compiler Infrastructure for Domain Specific Computation", CGO 2021, pp. 2-14,
  doi:10.1109/CGO51591.2021.9370308.
- Wonyeol Lee, Hangyeol Yu, Xavier Rival and Hongseok Yang (2020), "On Correctness of Automatic
  Differentiation for Non-Differentiable Functions", NeurIPS 2020, pp. 6719-6730, arXiv:2006.06903.
- Xavier Leroy (2009), "Formal Verification of a Realistic Compiler", Communications of the ACM
  52(7), 107-115, doi:10.1145/1538788.1538814.
- Amanda Liu, Gilbert Louis Bernstein, Adam Chlipala and Jonathan Ragan-Kelley (2022), "Verified
  Tensor-Program Optimization Via High-Level Scheduling Rewrites", Proc. ACM Program. Lang. 6
  (POPL), pp. 1-28, doi:10.1145/3498717.
- Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda and Lingming Zhang
  (2023), "NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers", ASPLOS
  2023, pp. 530-543, doi:10.1145/3575693.3575707.
- Nuno P. Lopes, David Menendez, Santosh Nagarakatte and John Regehr (2015), "Provably Correct
  Peephole Optimizations with Alive", PLDI 2015, pp. 22-32, doi:10.1145/2737924.2737965.
- The mathlib Community (2020), "The Lean Mathematical Library", CPP 2020, pp. 367-381,
  doi:10.1145/3372885.3373824.
- Augustus Odena, Catherine Olsson, David G. Andersen and Ian Goodfellow (2019), "TensorFuzz:
  Debugging Neural Networks with Coverage-Guided Fuzzing", ICML 2019, PMLR 97,
  https://proceedings.mlr.press/v97/odena19a.html.
- Pavel Panchekha, Alex Sanchez-Stern, James R. Wilcox and Zachary Tatlock (2015), "Automatically
  Improving Accuracy for Floating Point Expressions", PLDI 2015, pp. 1-11,
  doi:10.1145/2737924.2737959.
- Adam Paszke et al. (2021), "Getting to the Point: Index Sets and Parallelism-Preserving Autodiff
  for Pointful Array Programming", Proc. ACM Program. Lang. 5 (ICFP), pp. 1-29, doi:10.1145/3473593.
- Hung Viet Pham, Thibaud Lutellier, Weizhen Qi and Lin Tan (2019), "CRADLE: Cross-Backend
  Validation to Detect and Localize Bugs in Deep Learning Libraries", ICSE 2019, pp. 1027-1038,
  doi:10.1109/ICSE.2019.00107.
- Amir Pnueli, Michael Siegel and Eli Singerman (1998), "Translation Validation", TACAS 1998, LNCS,
  pp. 151-166, doi:10.1007/BFb0054170.
- Alexey Radul, Adam Paszke, Roy Frostig, Matthew J. Johnson and Dougal Maclaurin (2023), "You Only
  Linearize Once: Tangents Transpose to Gradients", Proc. ACM Program. Lang. 7 (POPL), pp.
  1246-1274, doi:10.1145/3571236.
- Jonathan Ragan-Kelley, Connelly Barnes, Andrew Adams, Sylvain Paris, Frédo Durand and Saman
  Amarasinghe (2013), "Halide: A Language and Compiler for Optimizing Parallelism, Locality, and
  Recomputation in Image Processing Pipelines", PLDI 2013, pp. 519-530, doi:10.1145/2491956.2462176.
- James K. Reed, Zachary DeVito, Horace He, Ansley Ussery and Jason Ansel (2022), "torch.fx:
  Practical Program Capture and Transformation for Deep Learning in Python", MLSys 2022,
  arXiv:2112.08429.
- Daniel Selsam, Percy Liang and David L. Dill (2017), "Developing Bug-Free Machine Learning Systems
  With Formal Mathematics", ICML 2017, PMLR 70, pp. 3047-3056,
  https://proceedings.mlr.press/v70/selsam17a.html.
- Justin Slepak, Olin Shivers and Panagiotis Manolios (2014), "An Array-Oriented Language with
  Static Rank Polymorphism", ESOP 2014, LNCS, pp. 27-46, doi:10.1007/978-3-642-54833-8_3.
- Alexey Solovyev, Marek S. Baranowski, Ian Briggs, Charles Jacobsen, Zvonimir Rakamarić and Ganesh
  Gopalakrishnan (2018), "Rigorous Estimation of Floating-Point Round-Off Errors with Symbolic
  Taylor Expansions", ACM Transactions on Programming Languages and Systems 41(1), 1-39,
  doi:10.1145/3230733.
- Philippe Tillet, H. T. Kung and David Cox (2019), "Triton: An Intermediate Language and Compiler
  for Tiled Neural Network Computations", MAPL 2019, pp. 10-19, doi:10.1145/3315508.3329973.
- Zan Wang, Ming Yan, Junjie Chen, Shuang Liu and Dongdi Zhang (2020), "Deep Learning Library
  Testing via Effective Model Generation", ESEC/FSE 2020, pp. 788-799, doi:10.1145/3368089.3409761.
- Anjiang Wei, Yinlin Deng, Chenyuan Yang and Lingming Zhang (2022), "Free Lunch for Testing:
  Fuzzing Deep-Learning Libraries from Open Source", ICSE 2022, pp. 995-1007,
  doi:10.1145/3510003.3510041.
- Jianzhou Zhao, Santosh Nagarakatte, Milo M. K. Martin and Steve Zdancewic (2012), "Formalizing the
  LLVM Intermediate Representation for Verified Program Transformations", POPL 2012, pp. 427-440,
  doi:10.1145/2103656.2103709.
