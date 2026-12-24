# tensormcca（Python）与 tensorMCCA（R）的镜像对照报告

- 对照的 R 代码：`Yiming-S/tensorMCCA` 的 `main`，提交 `3643e4b`，R 4.4.2。
- 对照的 Python 代码：本仓库当前版本，Python 3.13、NumPy 2.1、SciPy 1.15。
- 日期：2026-12-24。
- 报告里的数字都是这次核对时在本机重新运行得到的，复核方法见第 9 节。标有“（转译时的记录）”的两处例外，来自转译当时的一次性检查，没有保留成测试。

## 1. 结论

| 项目 | 结果 |
|---|---|
| R 包的函数（98 个顶层定义 + 5 个嵌套定义，共 103 个） | 28 个导出函数全部有对应；60 个内部函数全部有对应；15 个一行的小工具函数在 Python 中内联。没有遗漏。 |
| 导出函数的参数和默认值（28 个） | 18 个完全相同；10 个有差异，全部属于四类：新增 `rng`（8 个）、`parallel` 改为 `n_jobs`（其中 2 个）、`...` 写成 `**kwargs`（1 个）、R 的 `missing()` 改为默认 `None`（1 个）。见第 5 节。 |
| 返回值的结构（23 种对象） | 名称、顺序、形状全部相同（名称里的 `.` 和 `-` 写成 `_`）。见第 6 节。 |
| 数值结果，R 兼容模式（见下） | 806 个与 R 直接对照的测试全部通过。初始化和拟合共 202 个 R 有结果的用例中，199 个一致到舍入误差，迭代次数和成分顺序完全相同；其余 3 个是 R 自身结果不确定的情形。见第 7 节。 |
| 数值结果，默认模式 | 202 个用例中 181 个与 R 一致；21 个不同，每一个的原因都已定位：8 个来自特别标注的修改 F1，10 个来自偏离 D2，3 个是 R 自身结果不确定。见第 2、3 节。 |

**“R 兼容模式”是什么。** Python 包在少数地方有意不照搬 R 的做法。凡是会改变数值结果的地方，都做成了开关，集中在 `src/tensormcca/_compat.py`：默认关闭（用 Python 的做法），打开后逐条复现 R 的做法。所有与 R 对照的测试都在开关全开的状态下运行，所以它们检验的是转译本身；其余测试在默认状态下运行。这样可以把“转译是否忠实”和“有意的偏离”分开验证。

代码里每一处有意偏离都带有统一标记 `R-DIFF`，可以用下面的命令全部列出：

```
grep -rn "R-DIFF" src
```

## 2. 特别标注的修改：F1（`mcca_cor` 的起点）

这是唯一一处“R 给出确定结果、而 Python 有意给出不同结果”的算法修改，经你同意后做出。

| | |
|---|---|
| 位置 | `src/tensormcca/_bca.py`，函数 `mcca_cor_bca`（对应 R 的 `mcca.cor.bca`），标记 `R-DIFF F1`；开关 `_compat.START` |
| R 的做法 | 返回迭代中见过的目标值最大的点，**起点也算在内**。代码注释写明它假定起点满足约束，但起点来自对长向量的秩 1 逼近，对二阶及以上的数据并不满足得分正交约束。 |
| 后果 | 当后面的迭代点（都满足约束）目标值不超过起点时，R 返回的就是起点：这个成分的得分与前面成分相关，报告的目标值偏大，返回的 `block.score` 也不是返回的权重对应的得分。 |
| Python 默认的做法 | 起点只有在满足正交约束时才作为候选；判断标准是权重张量与每个约束张量夹角的余弦不超过 1e-8，与数据尺度无关。 |
| 关闭修改 | `tensormcca._compat.START = True`，行为与 R 完全相同。 |

**对参考数据的影响。** `mcca.cor` 共 45 个参考拟合，11 个被这处修改改变，全部是得分正交约束（`ortho = "score"`）；其余 34 个逐位不变。被改变的拟合中，出问题成分之前算出的成分逐位不变（测试 `test_correction_changes_only_the_infeasible_solutions` 逐例验证）。

| 用例 | R 的解中成分间得分的最大相关 | R 的目标值 | 修改后的目标值 |
|---|---|---|---|
| cor B score cca | 0.38 | 5.194, 4.708, 4.645 | 5.194, 4.645, 4.219 |
| cor B score svd | 0.27 | 5.318, 5.308, 4.880 | 5.318, 4.969, 4.154 |
| cor C score cca | 0.55 | 13.401, 12.216, 8.551 | 13.401, 12.216, 4.934 |
| cor C score svd | 0.56 | 13.401, 12.113, 8.970 | 13.401, 12.113, 5.110 |
| cor G score svd | 0.08 | 7.957, 6.745, 4.608 | 7.957, 6.745, 4.511 |
| cor H score svd | 0.08 | 7.957, 6.745, 4.608 | 7.957, 6.745, 4.511 |
| cor S score cca | 0.33 | 7.856, 6.735, 4.748 | 7.856, 6.730, 1.000 |
| cor S score svd | 0.23 | 7.856, 6.823, 4.732 | 7.856, 6.798, 1.000 |
| cor D score cca / svd、cor G r8 | R 在这三例中直接报错（见 E1、E7），无法比较 | | |

修改后，45 个拟合的成分间得分相关全部小于 1e-8，返回的得分与返回的权重一致（测试 `test_cor_solutions_satisfy_their_constraints`）。

更正：此前我说 C 数据第三个成分与前面成分的得分“相关达 0.77”，那个数是协方差；按相关系数算是 0.55。

**连带影响。** bootstrap 的每次重抽样都会重新拟合，所以目标为相关系数、得分正交的 bootstrap 结果也随之改变（参考用例中有 2 组）。置换检验不受影响，因为它在拟合前已把起点投影到约束上。

**修改带来的现象。** S 数据的第三个成分修改后目标值为 1.000：两个数据集的权重被约束压成了零，只剩一个数据集的方差。这是算法在约束下的真实迭代结果；R 报告的 4.7 是不满足约束的起点。

## 3. 其他有意偏离 R 的地方

### 3.1 会改变数值结果的偏离（有开关，可逐条恢复成 R 的做法）

| 编号 | 位置 | R 的做法 | Python 默认的做法 | 开关 | 对参考数据的影响 |
|---|---|---|---|---|---|
| D1 | `init.py`，`mcca_init_cca` | 奇异值与绝对值 1e-14 比较。秩亏数据（降阶后必然如此）的“数值零”奇异值是否被丢弃，取决于数据尺度和舍入误差；没丢弃时产生无意义的候选权重。 | 小于最大奇异值 1e-8 倍的丢弃（与 `mcca.init.svd` 相同的规则），结果与数据尺度无关。 | `SINGULAR_VALUES` | 无（参考数据特意缩小了尺度，使 R 的判断落在正确一侧）。数据放大 1000 倍时，R 的做法给出量级为 1e11 的权重（测试 `test_d1_singular_values`）。 |
| D2 | `tensor.py`，`tnsr3d_rk1` | 三阶张量某一维 ≤ 2 时，起点用整个奇异值向量循环相乘（并有警告），而不是第一个奇异值。 | 用第一个奇异值。 | `RANK1_START` | 10 个用例不同：S 数据的 4 个初始化（差 5e-4 到 1.2e-3）、S 数据的 5 个拟合（差 3e-6 到 4e-4）、`cor G weight alldim`（6e-5）。打开开关后全部与 R 一致（差异小于 1e-9）。 |
| D3 | `_optim.py` 的 `optim1d_cov`、`_bca.py` 的 `mcca_cov_bca_global` | 约束全为零时，搜索空间的第一个方向被丢掉。 | 不施加约束。 | `ZERO_CONSTRAINTS` | 无 |
| D4 | `_optim.py`，`optim2d_cov` | 方差权重非零且数据第一维为 1 时，数据排列顺序错误。 | 用通用公式。 | `LAYOUT` | 无 |
| D6 | `mcca.py`，`mcca_cor` | CCA 初始化的选项 `k`、`optim` 从 `control` 而不是 `control$init` 读取。 | 从 `control["init"]` 读取。 | `CONTROL` | 无 |

### 3.2 会改变数值结果、但无法恢复成 R 的做法的偏离

| 编号 | 位置 | 说明 |
|---|---|---|
| D5 | `simulation.py`，`_reflection_sign` | `simulate.v` 在约束为 `"cyclical"` 或 `"random"` 且张量个数约 ≥ 5 时，某些向量的符号在 R 里由舍入误差的符号决定，R 自己在不同机器上也不可复现。Python 把这种符号固定为正。含这种情形的参考用例里，部分与 R 符号不同，两边都满足约束；测试对每一例验证了：存在一组符号选择使结果与 R 一致（1e-10 以内）。转译时的记录是 15 例中 10 例符号不同。 |
| D7 | `_utils.py`，`_pivoted_qr` | 判断秩时 Python 用带主元的 QR，R 按列的先后顺序判断。只有当某一列的独立部分恰好是其范数的约 1e-7 倍时两者才可能不同（转译时的记录：随机构造的 400 个矩阵中有 2 个）。`kkt` 用的是逐行移植的 R 规则。 |
| — | 全部 | 奇异值分解和特征分解用 LAPACK，R 的部分调用用 RSpectra。结果相同到舍入误差，但奇异向量的符号可能不同，这只影响第 7.3 节列出的“贪心搜索”一种情形。 |

### 3.3 R 直接报错、Python 给出结果的地方

| 编号 | 位置 | R 的行为 |
|---|---|---|
| E1 | `_optim.py`，`optim_gen_cor` | 数据为 5 阶及以上时 `mcca.cor` 报错（R ≥ 4.3）。 |
| E2 | `constraints.py`，`separable` | `w` 非对角元有零、目标为相关系数时 `mcca.init.svd` 报错（R ≥ 4.3）。 |
| E3 | `core.py` 等 | 向量形式的数据集在多处报错：给定初始权重时的 `mcca.cov` / `mcca.cor`、`mcca.init.random`、权重正交且成分数 > 1 时的 `set.ortho.mat`。 |
| E4 | `tensor.py`，`tnsr_rk1`、`tnsr3d_rk1` | 四阶及以上且初始分解的核为负时结果为 NaN；`maxit = 0` 时报错。 |
| E5 | `_optim.py`，`optim2d_cov` | 无目标项的特殊情形返回长度错误的列表。 |
| E6 | `mcca.py`，`mcca_cov` | `init = "svd"` 时 `control$init$optim` 被传给没有该参数的函数。 |
| E7 | `init.py`，`mcca_init_cca` | 某个数据集被降阶成零时下标越界（例如 `mcca.cor` 取 8 个成分）。 |
| E8 | `_optim.py`，`optim1d_cov` | 舍入使求根区间两端同号时 `uniroot` 报错。 |
| E9 | `bootstrap.py` | `target` 或 `type` 里有重复名称时报错。 |
| E10 | `simulation.py` | `simulate.factor.model.cor` 在 `n = 1` 且 `r > 1` 时报错；`p` 不是列表且有多个维度时报错。 |
| E11 | `core.py`，`scale_v` | 得分方差无定义时报错；Python 返回零权重。 |
| E12 | 多处 | 参数检查提前（`nperm`、`nboot`、传给 `permutation_test` / `kkt` / `hessian` 的拟合对象等），无效输入给出明确的错误信息。 |

### 3.4 接口上的差异

| 编号 | 说明 |
|---|---|
| I1 | 8 个用到随机数的函数增加参数 `rng`（R 用全局的 `set.seed`）。 |
| I2 | `permutation_test`、`mcca_boot` 的 `parallel` 改为 `n_jobs`；缺少 joblib 时报错，R 是警告后顺序执行。 |
| I3 | 下标从 0 开始：`control["ortho"]["cnstr"]`、`call_args["comp_order"]`、`call_args["ortho_cnstr"]` 里的模式编号、错误信息里的编号。 |
| I4 | `tnsr_vec_prod` 剩一个模式时返回一维数组，R 返回单列矩阵；`modes` 默认 `None`。 |
| I5 | `mcca_boot_ci` 结果里的 `normal-debiased` 写成 `normal_debiased`；R 的属性 `"nvalid"` 是结果里的一项。 |
| I6 | `mcca_boot` 关于协方差矩阵非半正定的警告只在开启修正时给出（R 在关闭修正时也会给出，内容与情况不符）。 |

## 4. 照原样复现的 R 行为

下面这些 R 的行为看起来不是本意，但 R 给出确定的结果，Python 逐一复现，没有改动。

| R 函数 | 行为 |
|---|---|
| `mcca.cov`，`ortho = "score"` | 数据是张量时，第一个之后的成分目标值常常很小（例如 0.95，对比权重正交时的 25.2）。 |
| `optim3D.cor` | 每次调用只对三个模式各更新一遍（收敛判断在第一次迭代就成立）。 |
| `optim1D.cov`、`optim2D.cor` | 数据某一维为 1 且有得分约束时，一个理论上为零的量与 1e-14 比较，第一个成分之后该数据集的权重是保留还是置零取决于舍入误差。 |
| `optim.gen.cov` | 方差权重非零且数据 ≥ 4 阶时，块更新对舍入误差量级的扰动敏感。 |
| `separable` | 超过 3 个数据集时，对角可自由调整的 `w` 永远被判为不可分。 |
| `mcca.init.svd`、`mcca.init.cca` | 直接调用时标量 `w` 被换成全 1 矩阵；超过 5 个数据集时的贪心搜索依赖奇异向量的任意符号；数据集分成互不相连的几组时，除一组外其余的起点是任意的。 |
| `simulate.v` | `r = 1` 时本应把 `ortho` 设为 `"none"` 的语句是一个比较，不起作用。 |
| `simulate.factor.model.*` | 传给 `noise.cov` 或 `x.cov` 的数值矩阵被当作方差向量读取。 |

## 5. 导出函数的参数与默认值

用 R 的 `formals()` 和 Python 的 `inspect.signature()` 逐个比较了 28 个导出函数。参数名按“点换下划线”对应，默认值逐个比较。

完全相同（18 个）：`canon.scores`、`hessian`、`hosvd`、`kkt`、`mcca.boot.ci`、`mcca.init.cca`、`mcca.init.svd`、`objective.cor`、`objective.cov`、`objective.gradient`、`outer.prod`、`scale.v`、`tnsr.mat.prod`、`tnsr.rk1`、`tnsr.rk1.cp`、`tnsr.rk1.expand`、`tnsr.rk1.nrm`、`tnsr3d.rk1`。

有差异（10 个）：

| R 函数 | 差异 |
|---|---|
| `mcca.cov`、`mcca.cor`、`mcca.init.random`、`simulate.v`、`simulate.factor.model.cov`、`simulate.factor.model.cor` | Python 多一个参数 `rng`，其余相同 |
| `permutation.test`、`mcca.boot` | R 的 `parallel` 在 Python 中是 `n_jobs`；Python 多一个 `rng` |
| `check.arguments` | R 的 `...` 对应 Python 的 `**kwargs` |
| `tnsr.vec.prod` | `modes` 在 R 中无默认值（用 `missing()` 判断），Python 默认 `None`，行为相同 |

## 6. 返回值的结构

对同样规模的输入分别调用两边的函数，比较返回对象各项的名称、顺序和形状，共 23 种对象，全部相同：`mcca.cov` 和 `mcca.cor` 的结果及其 `call.args`（15 项）、正交约束的两种存储形式、`permutation.test`、`mcca.boot`（整体、单次重抽样、原始估计）、`mcca.boot.ci`（整体及权重、得分协方差、得分相关、噪声协方差四类结果）、`kkt`、`hessian`、两个模拟函数、`simulate.v`、`hosvd`、`canon.scores`、`mcca.init.cca`、`objective.gradient`。

这次核对中发现并改正了两处此前与 R 不一致的地方（都在 `mcca_boot_ci`）：结果各项的顺序现在与 R 相同（全局得分在块得分之前）；权重的 `bias` 和 `se` 现在与 R 一样是向量（按列优先展开的张量），不再整形成张量。

## 7. 数值对照

### 7.1 逐函数（R 兼容模式）

| R 函数 | 用例数 | 最大相对差异 |
|---|---|---|
| `tnsr.vec.prod` | 7 | 3.5e-15 |
| `tnsr.mat.prod` | 4 | 3.8e-15 |
| `outer.prod`、`tnsr.rk1.expand` | 2 | 1.2e-15 |
| `tnsr.rk1.nrm` | 4 | 5.4e-15 |
| `tnsr.rk1.cp` | 2 | 8.4e-15 |
| `tnsr.rk1`、`tnsr3d.rk1` | 14 | 1.9e-14 |
| `hosvd` | 5 | 1.6e-14 |
| `scale.v` | 5 | 6.9e-15 |
| `canon.scores` | 1 | 4.8e-15 |
| `objective.cov` | 4 | 1.3e-13 |
| `objective.cor` | 3 | 3.3e-15 |
| `objective.gradient` | 2 | 8.3e-15 |
| `deflate.x`（内部） | 3 | 3.1e-15 |
| `separable`（内部） | 10 | 3.5e-15 |
| `set.ortho.mode`（内部） | 4 | 完全相同 |
| `cosine.dist`、`reorient`、`tnsr.rk1.wrapper`、`tnsr.rk1.score`、`check.solution`（R 中未被调用的内部函数） | 24 | 8.7e-15 |
| `optimize`、`uniroot`（R 自带函数的逐行移植） | 7 | 小于 1e-13，打印的 17 位数字完全相同 |
| `mcca.init.svd` | 30 | 7.1e-12 |
| `mcca.init.cca` | 34（另有 1 例见 7.3） | 1.6e-13 |
| `mcca.init.random`（重放 R 的随机数） | 3 | 4.0e-15 |
| `mcca.cov` | 99（另有 2 例见 7.3，2 例 R 报错） | 目标值 7.5e-11，权重 6.6e-9，迭代次数全部相同 |
| `mcca.cor` | 36（另有 9 例 R 报错） | 目标值 2.5e-10，权重 1.1e-8，迭代次数全部相同 |
| `permutation.test`（重放 R 的置换） | 66 | 置换统计量全部在 1e-7 以内，65 例在 1e-8 以内；p 值在 1e-12 以内 |
| `mcca.boot`（重放 R 的抽样序号） | 31 组 | 29 组在 1e-13 以内；1 组（梯度法）在 1e-8 以内；另有 1 组见 7.3 |
| `mcca.boot.ci`（直接用 R 的 bootstrap 对象） | 20 | 1e-13 以内 |
| `kkt`、`hessian`（用 R 的拟合对象） | 162 | 1e-11 以内 |
| `simulate.v`、`simulate.factor.model.cov`、`simulate.factor.model.cor`（重放 R 的随机数） | 249 | 1e-13 以内 |

### 7.2 默认模式与 R 不同的全部用例

初始化和拟合共 202 个 R 有结果的用例，默认模式下 21 个与 R 的差异超过 1e-6。逐个打开开关，找出了每一例的原因：

| 原因 | 用例 |
|---|---|
| F1（8 例） | cor B score cca、cor B score svd、cor C score cca、cor C score svd、cor G score svd、cor H score svd；cor S score cca、cor S score svd（这两例同时还需要 D2） |
| D2（10 例） | 初始化：mcca.init.svd S cov.global、mcca.init.svd S cor、mcca.init.cca S cov.global、mcca.init.cca S cor；拟合：cov S global score cca、cov S global score svd、cov S global weight svd、cor S weight cca、cor S weight svd、cor G weight alldim |
| R 自身结果不确定（3 例） | 见 7.3 |

### 7.3 R 自身结果不确定、无法逐位对照的情形

| 用例 | 原因 | 实际差异 |
|---|---|---|
| `mcca.init.cca(optim = "greedy")`，C 数据；以及用它做起点的 `cov C greedy` 拟合 | 贪心搜索依赖奇异向量的符号，RSpectra 和 LAPACK 给出的符号不同 | 起点 0.37；拟合后目标值 6e-6、权重 1e-4 |
| `cov E block score cca` | 数据某一维为 1，结果取决于舍入误差（见第 4 节） | 第一个成分相同，之后不同 |
| bootstrap 的 “A w1” | 见第 4 节 `optim.gen.cov` | 2.7e-6 |

另外，以下情形 R 的结果本身不唯一，参考数据有意避开了：目标为相关系数且两个数据集的变量数之和超过个体数；以及 D1 所述数据尺度较大的情形（此时 R 的结果每次运行都可能不同）。

## 8. 没有与 R 对照的部分

- R 报错的 11 个拟合用例（E1、E3、E7）：Python 能运行，结果只做了约束是否满足的检查。
- 随机扫描顺序（`sweep = "random"`）和随机选择约束模式在 `mcca.cov` / `mcca.cor` 中没有与 R 对照（R 的 `sample` 无法录制）；置换检验中的这两种随机选项对照过。
- 并行路径（`n_jobs`）只验证了与顺序执行结果相同，没有与 R 的 `foreach` 对照。
- 超过 5 个数据集的情形没有参考用例。
- 测试只在本机的 Python 3.13 上运行过；代码按 Python 3.9 的语法检查过，没有在更旧的版本上实际运行。

## 9. 复核方法

```
pytest                         # 全部 1357 个测试（1356 个通过；1 个跳过，因为 R 在该用例上报错）
pytest -k matches_r            # 只跑与 R 直接对照的 806 个（R 兼容模式）
pytest tests/test_compat.py    # 每个开关的默认行为和 R 行为
grep -rn "R-DIFF" src          # 列出代码中所有有意偏离 R 的位置
```

重新生成 R 的参考结果：安装 R 包后，在 `tests/reference/` 下依次用 `Rscript` 运行 `make_reference_*.R`。

## 附录：R 函数与 Python 函数逐一对应

| R 文件 | R 函数 | 类型 | Python 对应 | Python 文件 |
|---|---|---|---|---|
| `canon.scores.R` | `canon.scores` | 导出 | `canon_scores` | `core.py` |
| `check.arguments.R` | `check.arguments` | 导出 | `check_arguments` | `core.py` |
| `check.solution.R` | `check.solution` | 内部 | `check_solution` | `_unused.py` |
| `deflation.R` | `deflate.x` | 内部 | `deflate_x` | `constraints.py` |
| `hessian.R` | `hessian` | 导出 | `hessian` | `diagnostics.py` |
| `hessian.R` | `hessian.internal` | 内部 | `_hessian_internal` | `diagnostics.py` |
| `hessian.R` | `cpfun` | 内部 | （内联：向量内积） |  |
| `hosvd.R` | `hosvd` | 导出 | `hosvd` | `tensor.py` |
| `hosvd.R` | `left.singular.vectors` | 内部 | `_left_singular_vectors` | `tensor.py` |
| `kkt.R` | `kkt` | 导出 | `kkt` | `diagnostics.py` |
| `kkt.R` | `gradfun` | 内部 | `gradfun` | `_unused.py` |
| `kkt.R` | `axisgradfun` | 内部 | axisgradfun（嵌套于 kkt） | `diagnostics.py` |
| `mcca.boot.R` | `mcca.boot` | 导出 | `mcca_boot` | `bootstrap.py` |
| `mcca.boot.R` | `test` | 内部 | test（嵌套于 mcca_boot） | `bootstrap.py` |
| `mcca.boot.R` | `calculate.score.cov` | 内部 | `calculate_score_cov` | `bootstrap.py` |
| `mcca.boot.R` | `cross.score.cov` | 内部 | cross_score_cov（嵌套） | `bootstrap.py` |
| `mcca.boot.R` | `calculate.residuals` | 内部 | `calculate_residuals` | `bootstrap.py` |
| `mcca.boot.R` | `calculate.noise.cov` | 内部 | `calculate_noise_cov` | `bootstrap.py` |
| `mcca.boot.R` | `mcca.boot.single` | 内部 | `mcca_boot_single` | `bootstrap.py` |
| `mcca.boot.R` | `align.signs` | 内部 | `align_signs` | `bootstrap.py` |
| `mcca.boot.R` | `cpfun` | 内部 | （内联：向量内积） |  |
| `mcca.boot.R` | `cov2cor.psd` | 内部 | `cov2cor_psd` | `bootstrap.py` |
| `mcca.boot.ci.R` | `mcca.boot.ci` | 导出 | `mcca_boot_ci` | `bootstrap.py` |
| `mcca.boot.ci.R` | `not.finite` | 内部 | `_not_finite_real` | `bootstrap.py` |
| `mcca.boot.ci.R` | `same.shape` | 内部 | `_same_shape` | `bootstrap.py` |
| `mcca.boot.ci.R` | `restore.cor.ci` | 内部 | `_restore_cor_ci` | `bootstrap.py` |
| `mcca.boot.ci.R` | `cor.ci` | 内部 | cor_ci（嵌套） | `bootstrap.py` |
| `mcca.boot.ci.R` | `build.cor.ci` | 内部 | `build_cor_ci` | `bootstrap.py` |
| `mcca.boot.ci.R` | `fill` | 内部 | （内联于 build_cor_ci） | `bootstrap.py` |
| `mcca.boot.ci.R` | `build.ci` | 内部 | `build_ci` | `bootstrap.py` |
| `mcca.boot.ci.R` | `vec2cov` | 内部 | `vec2cov` | `bootstrap.py` |
| `mcca.boot.ci.R` | `vec2cor` | 内部 | `vec2cor` | `bootstrap.py` |
| `mcca.cor.R` | `mcca.cor` | 导出 | `mcca_cor` | `mcca.py` |
| `mcca.cor.bca.R` | `mcca.cor.bca` | 内部 | `mcca_cor_bca` | `_bca.py` |
| `mcca.cov.R` | `mcca.cov` | 导出 | `mcca_cov` | `mcca.py` |
| `mcca.cov.bca.R` | `mcca.cov.bca.block` | 内部 | `mcca_cov_bca_block` | `_bca.py` |
| `mcca.cov.bca.R` | `mcca.cov.bca.global` | 内部 | `mcca_cov_bca_global` | `_bca.py` |
| `mcca.cov.bca.R` | `unitfun` | 内部 | `_unit` | `_bca.py` |
| `mcca.cov.bca.R` | `cpfun` | 内部 | （内联：向量内积） |  |
| `mcca.gradient.R` | `mcca.gradient.scale` | 内部 | `mcca_gradient_scale` | `_bca.py` |
| `mcca.gradient.R` | `objective.fn` | 内部 | objective_fn（嵌套） | `_bca.py` |
| `mcca.gradient.R` | `mcca.gradient.rotate` | 内部 | `mcca_gradient_rotate` | `_bca.py` |
| `mcca.gradient.R` | `objective.fn` | 内部 | objective_fn（嵌套） | `_bca.py` |
| `mcca.init.cca.R` | `mcca.init.cca` | 导出 | `mcca_init_cca` | `init.py` |
| `mcca.init.random.R` | `mcca.init.random` | 导出 | `mcca_init_random` | `init.py` |
| `mcca.init.svd.R` | `mcca.init.svd` | 导出 | `mcca_init_svd` | `init.py` |
| `objective.R` | `objective.internal` | 内部 | `objective_internal` | `core.py` |
| `objective.R` | `objective.cor` | 导出 | `objective_cor` | `core.py` |
| `objective.R` | `objective.cov` | 导出 | `objective_cov` | `core.py` |
| `objective.R` | `objective.gradient` | 导出 | `objective_gradient` | `core.py` |
| `optim.block.cor.R` | `optim.block.cor` | 内部 | `optim_block_cor` | `_optim.py` |
| `optim.block.cor.R` | `optim1D.cor` | 内部 | `optim1d_cor` | `_optim.py` |
| `optim.block.cor.R` | `optim2D.cor` | 内部 | `optim2d_cor` | `_optim.py` |
| `optim.block.cor.R` | `optim3D.cor` | 内部 | `optim3d_cor` | `_optim.py` |
| `optim.block.cor.R` | `optim.gen.cor` | 内部 | `optim_gen_cor` | `_optim.py` |
| `optim.block.cov.R` | `optim.block.cov` | 内部 | `optim_block_cov` | `_optim.py` |
| `optim.block.cov.R` | `optim1D.cov` | 内部 | `optim1d_cov` | `_optim.py` |
| `optim.block.cov.R` | `g` | 内部 | g（嵌套于 optim1d_cov） | `_optim.py` |
| `optim.block.cov.R` | `optim2D.cov` | 内部 | `optim2d_cov` | `_optim.py` |
| `optim.block.cov.R` | `optim.gen.cov` | 内部 | `optim_gen_cov` | `_optim.py` |
| `optim.combn.R` | `optim.combn.exact` | 内部 | `optim_combn_exact` | `init.py` |
| `optim.combn.R` | `optim.combn.greedy` | 内部 | `optim_combn_greedy` | `init.py` |
| `permutation.test.R` | `permutation.test` | 导出 | `permutation_test` | `permutation.py` |
| `permutation.test.R` | `project.start` | 内部 | `_project_start` | `permutation.py` |
| `permutation.test.R` | `feasible.start` | 内部 | `_feasible_start` | `permutation.py` |
| `permutation.test.R` | `mcca.perm` | 内部 | `_mcca_perm` | `permutation.py` |
| `scaling.R` | `scale.v` | 导出 | `scale_v` | `core.py` |
| `scaling.R` | `nrmfun` | 内部 | （内联：向量范数） |  |
| `scaling.R` | `scalefun` | 内部 | （内联） |  |
| `scaling.R` | `scalefun` | 内部 | （内联） |  |
| `scaling.R` | `scalefun` | 内部 | （内联） |  |
| `separable.R` | `separable` | 内部 | `separable` | `constraints.py` |
| `set.ortho.cnstr.R` | `set.ortho.mode` | 内部 | `set_ortho_mode` | `constraints.py` |
| `set.ortho.cnstr.R` | `set.ortho.mat` | 内部 | `set_ortho_mat` | `constraints.py` |
| `simulate.factor.model.R` | `simulate.v` | 导出 | `simulate_v` | `simulation.py` |
| `simulate.factor.model.R` | `randvec` | 内部 | `_randvec` | `simulation.py` |
| `simulate.factor.model.R` | `simulate.factor.model.cov` | 导出 | `simulate_factor_model_cov` | `simulation.py` |
| `simulate.factor.model.R` | `eigen.cov` | 内部 | `_eigen_cov` | `simulation.py` |
| `simulate.factor.model.R` | `simulate.factor.model.cor` | 导出 | `simulate_factor_model_cor` | `simulation.py` |
| `tnsr.mat.prod.R` | `tnsr.mat.prod` | 导出 | `tnsr_mat_prod` | `tensor.py` |
| `tnsr.mat.prod.R` | `tnsr.rk1.mat.prod` | 内部 | `tnsr_rk1_mat_prod` | `tensor.py` |
| `tnsr.rk1.R` | `tnsr.rk1` | 导出 | `tnsr_rk1` | `tensor.py` |
| `tnsr.rk1.R` | `tnsr.rk1.score` | 内部 | `tnsr_rk1_score` | `_unused.py` |
| `tnsr.rk1.R` | `gradfun` | 内部 | gradfun（嵌套于 tnsr_rk1_score） | `_unused.py` |
| `tnsr.rk1.R` | `objfun` | 内部 | objfun（嵌套于 tnsr_rk1_score） | `_unused.py` |
| `tnsr.rk1.R` | `tnsr3d.rk1` | 导出 | `tnsr3d_rk1` | `tensor.py` |
| `tnsr.rk1.R` | `scalefun` | 内部 | （内联） |  |
| `tnsr.rk1.R` | `tnsr.rk1.ortho` | 内部 | `tnsr_rk1_ortho` | `tensor.py` |
| `tnsr.rk1.R` | `cpfun` | 内部 | （内联：向量内积） |  |
| `tnsr.vec.prod.R` | `tnsr.vec.prod` | 导出 | `tnsr_vec_prod` | `tensor.py` |
| `utils.R` | `dimfun` | 内部 | （内联：数组的 shape） |  |
| `utils.R` | `tnsr.rk1.nrm` | 导出 | `tnsr_rk1_nrm` | `tensor.py` |
| `utils.R` | `sqnrmfun` | 内部 | （内联） |  |
| `utils.R` | `tnsr.rk1.cp` | 导出 | `tnsr_rk1_cp` | `tensor.py` |
| `utils.R` | `cpfun` | 内部 | （内联：向量内积） |  |
| `utils.R` | `outer.prod.nodim` | 内部 | `outer_prod_nodim` | `tensor.py` |
| `utils.R` | `outer.prod` | 导出 | `outer_prod` | `tensor.py` |
| `utils.R` | `tnsr.rk1.expand` | 导出 | `tnsr_rk1_expand` | `tensor.py` |
| `utils.R` | `cosine.dist` | 内部 | `cosine_dist` | `_unused.py` |
| `utils.R` | `nrmfun` | 内部 | （内联：向量范数） |  |
| `utils.R` | `cpfun` | 内部 | （内联：向量内积） |  |
| `utils.R` | `tnsr.rk1.wrapper` | 内部 | `tnsr_rk1_wrapper` | `_unused.py` |
| `utils.R` | `reorient` | 内部 | `reorient` | `_unused.py` |
