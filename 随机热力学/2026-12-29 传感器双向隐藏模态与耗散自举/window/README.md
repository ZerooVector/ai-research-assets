# 从有限时间窗估计传感器耗散

若能取零等待的右极限并观测一个完整计数积分，另见[最优 16 阶](十六阶.md)和[固定权重的最低充分阶](阶数分界.md)。下面的有限窗口与这些极限观测分开计算。

[全局分界](../signal/弱信号.md)要求完整平稳记录。[加权计数下界](../加权计数分界.md)把观测压到一个快速翻转增长率和一个积分。这里进一步只用两个有限长度的观测实验，允许未知的状态数、任意大的隐藏跳率和任意可见连接。给定观测期望的单侧误差即可使用。未假定从一条有限样本路径能无误差地恢复这些期望。

## 1　观测

平均翻转率取一，$N_t$ 从平稳时刻起计。取任意有限 $T_f>0$，测

$$
 I=\int_0^{T_f}e^{-\lambda t}\mathbb E_\pi[\beta^{N_t}]\,dt,\qquad
 Y=e^{-\lambda T_f}\mathbb E_\pi[\beta^{N_{T_f}}].
$$

再以翻转时刻为起点，计其后连续 $k-1$ 个等待都不大于 $\tau$ 的概率 $P_k(\tau)$。包括起点共 $k\ge 2$ 次翻转，总用时不超过 $(k-1)\tau$。起点按翻转次数采样，不能从随机平稳时刻开始计第一个等待。以 $s=\sqrt{1-d^2}$ 归一化，

$$
 b_k=\frac{P_k(\tau)}{s^k\tau^{k-1}},\qquad
 \tau>0.
$$

也允许 $\tau=0$，此时按右极限取 $b_k=\pi M^k\mathbf1/s^k$。该极限需知道零间隔密度。下文的正窗口公式不要求估计密度。每一式都可以把 $I,Y,b_k$ 换为各自上界。

## 2　结果

在任一已核验的加权证书上取 $B_*,K,S,\beta,\lambda,n,P,h,r,\phi,A,C$ 及 $U$。参照积分为 $I_\infty=(B_*-1)/K$。可用区域为[弱信号](../signal/弱信号.md)、[中间信号](../signal/README.md)、[强信号](../signal/强信号.md)和[单信号复算](../加权计数分界.md)。在[快速翻转充分区](../快速翻转分界.md)也可取 $q=1,\ \lambda=\beta=n=0$，$0^0=1$。各段的具体常数和负尾部处理见第 3 节。

在 $v\le B_*$ 上，记 $0<m\le C(v)\le M_c$，$A_+=\sup A(v),\ a_0=(P+nh)/(1-\beta)$。取
$$
 p=\frac{k}{k-1},\quad \psi(v)=C(v)^{p/2},\qquad
 D_j=\int_{-\infty}^{B_*}(B_*-v)^j\psi'(v)^2\,dv,\quad j=0,1 .
$$
负尾段的 $C$ 保持常数。取任意 $\alpha>0$，定义

$$
 \begin{aligned}
 \Delta&=\max_{c=m,M_c}(\alpha c^p-c),\qquad
 H_k=\frac1k\left(\frac{1-1/k}{\alpha}\right)^{k-1},\\
 L&=U-KS(I-I_\infty)-K(A_++a_0)Y,\\
 E&=M_c^p+D_1+KD_0 Y.
 \end{aligned}
$$

**有限观测下界。** 同一有限网络的稳态熵产生率满足

$$
 \boxed{\displaystyle
 \sigma\ge\frac{L-2(\Delta+H_k b_k+\alpha \tau E)}{1+\alpha\tau M_c^p/2}. }\tag{1}
$$

可与零取大。$D_0,D_1,A_+,M_c$ 可用保守上界，$m$ 可用正下界。下式是本页常用的选择，等化 $\Delta$ 中的两端损失，
$$
 \alpha=\frac{M_c-m}{M_c^p-m^p}.
$$
$m=M_c$ 时取连续延拓。$\Delta$ 可以是负数，不能把它和 $H_k b_k$ 分开解释为损失。

**收敛。** 对参照数据，取偶数 $k$，$\tau=0$ 时 $b_k=1$，上述割线选择有 $\Delta,H_k=O(1/k)$。若 $\tau>0$，参照的两阶乘积矩阵在 0 处为单位阵加 $O(\tau)$，故 $b_k\le(1+O(\tau))^{k/2}$。取 $\tau=O(1/k)$ 仍为有界。$D_j$ 对 $1\le p\le2$ 一致有界。参照的 $I_\infty-I$ 和 $Y$ 以速率 $\chi=h+\lambda-\sqrt{W+2\beta(g+d^2)+\beta^2r}>0$ 指数衰减。因此 $\tau=O(1/k),\ T_f\ge(\log k)/\chi$ 即得到与 $U$ 相差 $O(1/k)$ 的有限窗口下界。常数可依赖 $d,g$。正窗口式 (1) 留有误差。取零窗口密度且知道完整加权积分后，可以再用[阶数分界](阶数分界.md)给出的逐边余量。

## 3　截断计数积分时的末端项

记 $T=Q-M$，$u=M\mathbf1,\ u^-=M^\dagger\mathbf1,\ H=T+\operatorname{diag}u$。取
$$
 \mathcal L=\lambda I_{\rm mat}-T-\beta M,\quad y=e^{-\mathcal L T_f}\mathbf1,\quad
 X=B_*\mathbf1-K\int_0^{T_f}e^{-\mathcal L t}\mathbf1\,dt .
$$
即使无限积分发散也有 $y_i\ge0,\ \langle y\rangle=Y,\ X_i<B_*$。记 $\delta=\langle X\rangle-1=B_*-1-KI$。直接积分得到
$$
 \begin{aligned}
 HX&=2h-r+\beta r+\lambda X-(B_*-X)u+\beta M(B_*-X)-K y,\\
 \langle MX\rangle&=r-\frac{\lambda\delta-K Y}{1-\beta}.
 \end{aligned}\tag{2}
$$
这里 $M(B_*-X)$ 中的常数按常数列理解。与[加权计数式 (5)](../加权计数分界.md)相比，漂移给出 $-K\langle A_X y\rangle$，把 $\langle MX\rangle$ 移到下界一侧又给出 $-Ka_0Y$。于是总补偿至少为 $-K(A_++a_0)Y$。取 $T_f=0$ 时第二式给出 $\langle MX\rangle=B_*$，这也可检出 $Y$ 的符号。用 $I$ 直接替代无限积分并省略补偿，一般没有依据。

先用各证书的原始 $A,Z$ 代入 (2) 并求和，再将负尾部坐标提高到各自端点。下文的 $C(v)$ 均在截断端点之外保持端点值，原来的 $X$ 仍用于 (2)。弱信号的分式尾段本来已有恒定谱权，且分式奇点严格高于 $B_*$，故 $A_+<\infty$。快速翻转证书可按[对称外段](../加权计数分界.md)取 $l_*=1+(g+d)h/W$，在 $1-d-(g+d)l_*$ 截断。此时 $C=D+JU_v$ 等于[快速翻转逐边式](../快速翻转分界.md)中的 $sH(w)$，而两个有符号的 $\mathcal A$ 只会比该页取绝对值的估计更强。故紧区间上的逐边不等式仍成立。所有区域上 $C$ 的导数仅需在一个有限区间内积分。

令 $o_i=\sqrt{\pi_i}$，$w_i=o_i\sqrt{C(X_i)}$，令 $V_{ij}=\sqrt{M_{ij}M_{ji}}/s$。保留 [逐边式 (6)](../加权计数分界.md) 非负的结论，暂不使用谱半径假设。替换 $2\langle C\rangle$ 所需的量恰为 $2w^\top Vw$，于是
$$
 \sigma\ \ge\ L+2\langle C\rangle-2w^\top Vw .\tag{3}
$$
后两节分别从观测和隐边测试控制最后一项。

## 4　中间分布与路径不等式

令 $D$ 为实对称矩阵，$D_{ii}=T_{ii}$，$D_{ij}=\sqrt{T_{ij}T_{ji}}$ 对 $i\ne j$。令
$$
 R_\tau=\frac1\tau\int_0^\tau e^{tD}\,dt,\quad R_0=I_{\rm mat}.
$$
$D$ 的非对角元非负。$R_\tau$ 逐项非负且正定。对每个可见间隔都在 $[0,\tau]$ 独立积分，并把一条微观路径与逆路径的权重取几何平均。用算术平均压住几何平均得
$$
 b_k\ \ge\ o^\top V(R_\tau V)^{k-1}o .\tag{4}
$$
具体地，原密度是 $\pi M e^{t_1 T} M\cdots e^{t_{k-1}T}M\mathbf1$。在每个间隔内按隐藏跳数和跳时展开。逆序时交换首尾，指数等待因子不变，起点质量变成 $o_i o_j$，隐藏跳率变成 $D$ 的非对角元，可见跳率除以 $s$ 后变成 $V$。原积分与逆序积分相等。该推导包括所有隐藏跳数，不对相邻等待作独立性假设。

**路径引理。** 写 $R=R_\tau$，$z_i=o_i C(X_i)^{p/2}$，则
$$
 (w^\top Vw)^k\ \le\ b_k (z^\top R^{-1}z)^{k-1} .\tag{5}
$$

若 $W_0=w^\top Vw>0$，令 $Q_{ij}=w_i V_{ij}w_j/W_0$。其两边缘同为 $a_i=\sum_j Q_{ij}$。删去 $a_i=0$ 的下标，仅在正边缘集上选 $f>0$ 使 $P_{ij}=f_iR_{ij}f_j$ 也有边缘 $a$。存在性可由极小化 $f^\top R f/2-\sum_i a_i\log f_i$ 得到，正定性保证无穷远处发散，正边缘保证坐标趋于零时发散。将 $f$ 在删去的下标上延长为零，有 $f^\top R f=1$。

在 $2k$ 个连续位置上作一条概率路径，初始分布为 $a$，交替用 $Q_{ij}/a_i$ 和 $P_{ij}/a_i$ 转移，始末用 $Q$ 型边，共 $k$ 条 $Q$ 边，$k-1$ 条 $P$ 边。每个位置的边缘都是 $a$。对 (4) 右侧的路径和应用对数的 Jensen 不等式。代入 $Q,P$ 并取期望，首尾贡献 $2\sum a_i\log o_i$，$k$ 条可见边给 $k\log W_0-2k\sum a_i\log w_i$，内部有 $2(k-1)$ 个边缘因子。故
$$
 \begin{aligned}
 \log b_k&\ge k\log W_0-2(k-1)\sum_i a_i\log(z_i f_i/a_i)\\
 &\ge k\log W_0-2(k-1)\log(z^\top f)\\
 &\ge k\log W_0-(k-1)\log(z^\top R^{-1}z).
 \end{aligned}
$$
这里只对概率路径的支撑求和，其他项非负。最后一步用矩阵 Cauchy 不等式。$W_0=0$ 时直接成立。$p=k/(k-1)$ 正是使 $z_i^{k-1}=w_i^k/o_i$ 成立的指数。

## 5　未知跳率怎么消去

记 $\psi_i=\psi(X_i)$，隐藏无向边的平稳双向流为 $F,G$。按点流量平衡，对一切实 $\psi$ 有
$$
 \begin{aligned}
 -z^\top D z={}&\sum_{\rm 隐边}
 \left[
 \sqrt{FG}(\psi_i-\psi_j)^2+
 \tfrac12(\sqrt F-\sqrt G)^2(\psi_i^2+\psi_j^2)
 \right]
 +\tfrac12\langle(u+u^-)\psi^2\rangle .
 \end{aligned}
$$
故 $D\preceq0$。后两项合计不超过 $M_c^p(1+\sigma/4)$，因为 $(F-G)\log(F/G)\ge4(\sqrt F-\sqrt G)^2$。

令 $\eta(x)=\int_{-\infty}^x\psi'(v)^2\,dv$，$J_0(x)=\int_{-\infty}^x\eta(v)\,dv$。在隐边 $X_i<X_j$ 上，以 $F$ 为从低到高的流量，令 $W_v=F(X_j-v)+G(v-X_i)$。由于
$$
 \int_{X_i}^{X_j}\frac{dv}{W_v}=\frac{\log F-\log G}{F-G}\le\frac1{\sqrt{FG}},
$$
用 Cauchy 不等式得 $\sqrt{FG}(\psi_i-\psi_j)^2\le\int W_v\psi'(v)^2\,dv$。$F=G$ 取连续值，$X_i=X_j$ 无差分贡献。将右端对隐边求和，代入 (2)，得到
$$
 \begin{aligned}
 \sum_{\rm 隐边}\sqrt{FG}(\psi_i-\psi_j)^2
 &\le\langle HJ_0(X)-\eta(X)HX\rangle\\
 &\le\langle u[J_0(X)+(B_*-X)\eta(X)]\rangle+K D_0 Y\\
 &\le D_1+K D_0Y .
 \end{aligned}
$$
用到了 $\langle HJ_0(X)\rangle=\langle (u-u^-)J_0(X)\rangle$，$2h-r+\beta r+\lambda X\ge K>0$，以及 $M(B_*-X)\ge0$。中括号恰为积分至 $X$ 的一阶带权导数平方。隐边活动度可无界，上式仍不变。

按谱分解，$x/(1-e^{-x})\le1+x$ 对 $x\ge0$ 成立。于是 $R^{-1}\preceq I_{\rm mat}-\tau D$，且
$$
 z^\top R^{-1}z\le\langle C^p\rangle+\tau(E+M_c^p\sigma/4).
$$
对 (5) 用 $b^{1/k}v^{1-1/k}\le H_k b+\alpha v$，并对 $c\mapsto\alpha c^p-c$ 用凸性，代入 (3) 即得 (1)。

### 对照：只用谱权上限

保留相同的观测输入。对偶数 $k$，$R^{1/2} V R^{1/2}$ 的偶次幂正半定。由 (4) 中两端 $o\ge w/\sqrt{M_c}$ 和谱分解的幂均值不等式，
$$
 (w^\top Vw)^k\le M_c b_k(w^\top R^{-1}w)^{k-1}.
$$
于是可在 (1) 中同时替换
$$
 p\mapsto1,\quad \Delta\mapsto\max_{c=m,M_c}(\alpha-1)c,\quad
 H_k b_k\mapsto H_k M_c b_k .
$$
这条保守路线不需要构造中间分布。为只比较两种路径估计，两式分别使用自己的 $p$ 重算 $D_j$，不改变时间窗口、导数积分方法或观测输入。

## 6　同一窗口下的数值结果

固定 $d=3/5,\ g=12/5$，使用[随速率变化的原始权重](../加权计数分界.md)。$\lambda\simeq-0.34538171496515,\ \beta\simeq0.30184350554848$。取 $T_f=30,\ \tau=1/100$。参照给出 $I\in(2.6091876171727799,2.6091876171727801)$，$Y\in(0.0000095664575305,0.0000095664575306)$。完整记录最低值 $U\simeq1.13827199093$。下表用参照的三个观测期望作输入，成本均向下截断，频率列为近似值。

|$k$|$\log_{10}P_k(0.01)$|只取谱权上界|保留中间分布|
|---:|---:|---:|---:|
|2|−2.188|0.1453459020|0.8218237363|
|4|−6.378|0.6439297149|0.9740318731|
|8|−14.760|0.8595463192|1.0183372260|
|16|−31.525|0.9604077270|1.0369192904|
|64|−132.149|1.0351958984|1.0528854442|
|1024|−2145.084|1.0600370285|1.0608376778|

即使不测密度，只要求 $I,Y$ 各自偏高不超过 $10^{-4},10^{-5}$，以及二阶短等待概率偏高不超过 $10^{-4}$，仍能保证 $\sigma>0.7979$。这里的误差以表中参照的真值为基准。因为
$$
 \sigma\ge0.8218237363-
 1.507155\frac{10^{-4}}{0.8^2\cdot0.01}
 -1.835990\cdot10^{-4}-12.558767\cdot10^{-5}.
$$
这一层的 $P_2$ 约为 $0.006488$，四阶的 $P_4$ 约为 $4.19\cdot10^{-7}$。用这两个概率估计同样的相对精度，所需样本量会很不同。高阶行用来展示理论收敛，不能据此断言短实验一定能测到。$e^{-\lambda T_f}\beta^{N_{T_f}}$ 的二阶矩在[底表](window.json)单列为 `Y2`，取 $\lambda,\beta$ 分别为 $2\lambda,\beta^2$ 直接计算。对有限样本给出置信度还需说明抽样与相关性。

[96 行完整表](window.csv)含 $k=2$ 到 1024 的十二个偶数阶和八个窗口，另列 $T_f=\infty$ 的同阶对照。表的区间包围的是取定保守常数后计算出的**下界数值**，上端不表示物理耗散的上界。$D_j$ 使用 512 格区间积分的上端点作为确定常数，所以表中点数不是对连续导数积分精度的断言。两条路线按相同分格计算。保守版取 $\alpha=(1-1/k)(M_c/m)^{1/k}$，本表全部小于一。`shared` 版用第 2 节的割线，`uniform` 版用第 5 节的对照。

### 复算

在本目录运行 `python -B finite.py`。只用 CPython 3.12 标准库。[程序](finite.py)按 $10^{-22}$ 网格向外舍入。参照的两相位矩阵为
$$
 T=\begin{pmatrix}-h&g+d\\g-d&-h\end{pmatrix},\qquad
 M=\begin{pmatrix}0&1-d\\1+d&0\end{pmatrix}.
$$
第一项实验把 $T+\beta M-\lambda I_{\rm mat}$ 的两个指数模直接积分。第二项实验放在 $P=\tau^{-1}\int_0^\tau e^{tT}dt$ 上求 $(1/2,1/2)(M/s)(PM/s)^{k-1}\mathbf1$。保留 $\log_{10} P_k$ 避免记录罕见事件时下溢。指数参数缩放到 $[-1/8,1/8]$，取到 15 次再按平方还原。对数用 $\operatorname{artanh}$ 的前 28 项，$|(x-1)/(x+1)|\le2/5$，尾界 $2(2/5)^{57}/[57(1-4/25)]$ 小于一个网格单位。频率的对数另用[分数包围](../verify.py)。

对内段及两外段各用 128 格及 512 格，直接以每格上下面积包围 $D_j$。检查细格严格嵌套，所有已公开下界对粗格没有减弱。正窗口的 $Y$ 补偿系数应为 $K(A_++a_0)$，草稿曾在平稳恒等式中把 $KY$ 记成反号。已按 $T_f=0$ 及直接矩阵演化双重核验。初步保守估计还用 $D_1\le(B_*-v_{\min})D_0$ 及全局分母下界，现两版本均逐格积分，以隔离路径引理的改善。

另运行 `python -B audit.py`。从微观矩阵出发，用 75 位 Decimal 直接积分矩阵指数，检查三条八态实现、三条不同活动度的驱动环及一条无穷时积分发散的四态可逆链。后一例成本为零，$T_f=30$ 时 $I$ 超过 7062，最低坐标小于 $-44624$，仍满足带末端项的公式。共核对 96 个观测行与 2,090 项关系。此项为[数值交叉检查](audit.json)，严格数字来自上面的整数区间。

[最低充分偶数阶](阶数分界.md) · [逐边核验](核验.md) · [严格反例](反例.md) · [独立检查](audit.py) · [返回本题](../README.md)
