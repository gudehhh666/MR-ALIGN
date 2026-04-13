import abc
from dataclasses import dataclass
import json
import torch
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm






def stationary(P, max_iter=256, tol=1e-12):
    K = P.shape[0]
    pi = np.ones(K) / K
    for _ in range(max_iter):
        new = pi @ P
        if np.linalg.norm(new - pi, 1) < tol:
            break
        pi = new
    s = pi.sum()
    return pi / s if s > 0 else np.ones(K) / K

def dirichlet_posterior_mean(counts, allowed=None, alpha_val=0.5):
    C = np.array(counts, dtype=float, copy=True)
    K = C.shape[0]
    if allowed is None:
        A = np.full_like(C, alpha_val, dtype=float)
    else:
        A = np.where(allowed, alpha_val, 0.0)
        C = np.where(allowed, C, 0.0)

    num = C + A
    den = num.sum(axis=1, keepdims=True)
    P = np.zeros_like(num)
    np.divide(num, den, out=P, where=(den > 0))
    # handle empty rows by uniform over allowed
    for i in range(K):
        if den[i, 0] == 0:
            if allowed is None:
                P[i] = 1.0 / K
            else:
                mask = allowed[i]
                if mask.any():
                    P[i, mask] = 1.0 / mask.sum()
    return P

def fit_soft_em(
    obs,
    K,
    allowed=None,
    max_iter=5,
    tol=1e-4,
    damping=0.6,
    rho_mode='uniform'   # 'uniform' or 'pi'
):
    if allowed is None:
        allowed = np.ones((K, K), dtype=bool)
    else:
        allowed = allowed.astype(bool, copy=True)

    # Precompute candidate pairs per observation
    pairs_list = []
    IJ_sizes = []
    for (I, J) in obs:
        I = list(I); J = list(J)
        pairs = [(a, b) for a in I for b in J if allowed[a, b]]
        pairs_list.append(pairs)
        IJ_sizes.append((len(I), len(J)))

    # init P: per-row uniform on allowed
    P = dirichlet_posterior_mean(np.zeros((K, K)), allowed=allowed, alpha_val=1.0)
    last = P.copy()

    for _ in range(max_iter):
        if rho_mode == 'pi':
            pi = stationary(P)
        C = np.zeros((K, K), dtype=float)

        for (I_J, pairs, sizes) in zip(obs, pairs_list, IJ_sizes):
            if not pairs:
                continue
            I, J = I_J
            I = list(I); J = list(J)

            # rho_I(a)
            if rho_mode == 'pi':
                s = sum(pi[a] for a in I)
                rho = {a: (pi[a] / s) if s > 0 else 1.0/len(I) for a in I}
            else:
                rho = {a: 1.0 / len(I) for a in I}

            # omega_J(b) = 1/|J|
            omega = {b: 1.0 / len(J) for b in J}

            # unnormalized responsibilities
            ws = [rho[a] * P[a, b] * omega[b] for (a, b) in pairs]
            s = sum(ws)
            if s <= 0:
                rs = [1.0 / len(pairs)] * len(pairs)
            else:
                rs = [w / s for w in ws]

            # accumulate soft counts
            for (a, b), r_ab in zip(pairs, rs):
                C[a, b] += r_ab

        # M-step: Jeffreys update
        P_new = dirichlet_posterior_mean(C, allowed=allowed, alpha_val=0.1)
        P = (1 - damping) * P + damping * P_new

        if np.max(np.abs(P - last)) < tol:
            break
        last = P.copy()

    alpha_post = (np.where(allowed, 0.1, 0.0)) + C
    return P, alpha_post, C









def load_json(file_path: str) -> tuple[list, list, list, list]:
    thinking_step, thinking_helpness, label, kto_tag = [], [], [], []
    with open(file_path, 'r') as file:
        data = json.load(file)
    
    for item in data:
        thinking_step.append(item['thinking_step'])
        thinking_helpness.append(item['thinking_helpness'])
        label.append(item['label'])
        kto_tag.append(item['kto_tag'])
    
    return thinking_step, thinking_helpness, label, kto_tag




class Advantage(abc.ABC):
    def __init__(self, global_space: 'Space', positive_space: 'Space', negative_space: 'Space', log:bool=True, em:bool=False) -> None:
        super().__init__()
        self.global_space = global_space
        self.positive_space = positive_space
        self.negative_space = negative_space

        self.state_to_index = global_space.state_to_index
        print(f'------------------LOG IS {log}-------------------------------')
        print(f'------------------EM IS {em}---------------------------------')
        self.chosen_transfer = self.compute_advantage(True, log, em)
        self.rejected_transfer = self.compute_advantage(False, log, em)


    
    def compute_advantage(self, tag: bool, log:bool=True, em:bool=False):

        if tag == True:
            space = self.positive_space
        else:
            space = self.negative_space

        if em:
            transfer_result = space.transfer_matrix_with_em
            global_transfer_result = self.global_space.transfer_matrix_with_em
        else:
            transfer_result = space.transfer_matrix
            global_transfer_result = self.global_space.transfer_matrix

        # w 如果是0，则加一个很小的数
        # w = np.where(w == 0, 1e-10, w)
        # global_w = np.where(global_w == 0, 1e-10, global_w)
        if log:
            w = np.log(transfer_result) - np.log(global_transfer_result)
            w = np.nan_to_num(w, nan=0.0)

            w = np.clip(w, -1, 1)
        # 将w clip到 -2，2
        else:


            # normally set 2
            w = np.divide(transfer_result, global_transfer_result)
            w = np.nan_to_num(w, nan=0.0)
            w = np.clip(w, np.exp(-1), np.exp(1))

            # # set 1
            # w = np.divide(transfer_result, global_transfer_result)
            # w = np.nan_to_num(w, nan=0.0)
            # w = np.clip(w, np.exp(-1), np.exp(1))

        

        return w
    
    def print_w(self, out_dir):
        import matplotlib.pyplot as plt
        import seaborn as sns

        os.makedirs(out_dir, exist_ok=True)

        state_names = list(self.state_to_index.keys())
        try:
            w_positive = self.positive_space.transfer_result['transition_matrix']
            w_negative = self.negative_space.transfer_result['transition_matrix']
            w_global = self.global_space.transfer_result['transition_matrix']

        except:
            w_positive = self.positive_space.transfer_matrix_with_em
            w_negative = self.negative_space.transfer_matrix_with_em
            w_global = self.global_space.transfer_matrix_with_em

        print('w_positive', w_positive)
        print('=========================================')
        print('w_negative', w_negative)
        print('=========================================')
        print('w_global', w_global)
        print('=========================================')
        # exit()
        plt.figure(figsize=(12, 10))
        sns.heatmap(w_positive, xticklabels=state_names, 
                    yticklabels=state_names, cmap='coolwarm', 
                    annot=False, cbar=True)
        plt.title("Positive w")
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pos_w.png"))
        plt.close()

        plt.figure(figsize=(12, 10))
        sns.heatmap(w_negative, xticklabels=state_names, 
                    yticklabels=state_names, cmap='coolwarm', annot=False, cbar=True)
        plt.title("Negative w")
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "neg_w.png"))
        plt.close() 

        plt.figure(figsize=(12, 10))
        sns.heatmap(w_global, xticklabels=state_names, 
                    yticklabels=state_names, cmap='coolwarm', annot=False, cbar=True)
        plt.title("Global w")
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "global_w.png"))
        plt.close() 
        
        # return {'transfer_adv': w}
    
    def print_matrix(self, out_dir):
        import matplotlib.pyplot as plt
        import seaborn as sns

        os.makedirs(out_dir, exist_ok=True)

        w_positive = self.compute_advantage(True, log=False, em=True)
        w_negative = self.compute_advantage(False, log=False, em=True)
        print('w_positive', w_positive)
        print('=========================================')
        print('w_negative', w_negative)
        state_names = list(self.state_to_index.keys())

        # 计算两个矩阵的全局最小值和最大值，确保热力图刻度一致

        # ========= 预处理：去掉第一列与最后一行 =========
        M_pos = np.asarray(w_positive)[:-1, 1:]
        M_neg = np.asarray(w_negative)[:-1, 1:]
        assert M_pos.shape == M_neg.shape, "正负矩阵尺寸不一致，请检查输入。"

        x_labels = list(state_names)[1:]    # 去首列
        y_labels = list(state_names)[:-1]   # 去末行
        assert len(x_labels) == M_pos.shape[1] and len(y_labels) == M_pos.shape[0], "标签与矩阵尺寸不匹配。"

        # ========= 学术风格字体（Times 优先，多重回退；数学用 STIX）=========
        sns.set_theme(style="white")
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes",
                        "STIXGeneral", "DejaVu Serif", "CMU Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,

            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        })

        # ========= 颜色与归一化：e^{-1} ~ 1.0 ~ e^{+1}，1.0 为白色中心 =========
        V_MIN, V_CENTER, V_MAX = np.exp(-1.0), 1.0, np.exp(1.0)
        norm = TwoSlopeNorm(vmin=V_MIN, vcenter=V_CENTER, vmax=V_MAX)

        # 低~中等饱和度的发散色盘（学术观感，不发灰）
        cmap = sns.diverging_palette(210, 10, s=58, l=56, as_cmap=True)

        # ========= 版式：更宽更矮，并列两图 + 共用色条 =========
        fig = plt.figure(figsize=(8.2, 3.2))  # 宽 11.2, 高 3.2
        gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[1, 1, 0.045], wspace=0.18)
        ax1 = fig.add_subplot(gs[0, 0])    # 左图
        ax2 = fig.add_subplot(gs[0, 1])    # 右图
        cax = fig.add_subplot(gs[0, 2])    # 色条

        def draw_heat_left(ax, M, title):
            hm = sns.heatmap(
                M, ax=ax, cmap=cmap, norm=norm,
                xticklabels=x_labels, yticklabels=y_labels,  # 左图保留 From State
                cbar=False, linewidths=0.2, linecolor="white", square=True
            )
            ax.set_title(title, pad=4)
            ax.set_xlabel("To State")
            ax.set_ylabel("From State")

            ax.tick_params(axis='x', bottom=True, labelbottom=True, top=False)
            plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor')

            ax.tick_params(axis='y', which='both', left=True, labelleft=True)
            ax.yaxis.set_ticks_position('left')
            ax.yaxis.set_label_position('left')
            for t in ax.get_yticklabels():
                t.set_rotation(0)
                t.set_color('black')
            return hm

        def draw_heat_right(ax, M, title):
            hm = sns.heatmap(
                M, ax=ax, cmap=cmap, norm=norm,
                xticklabels=x_labels, yticklabels=False,   # 右图隐藏 From State
                cbar=False, linewidths=0.2, linecolor="white", square=True
            )
            ax.set_title(title, pad=4)
            ax.set_xlabel("To State")
            ax.set_ylabel("")

            ax.tick_params(axis='x', bottom=True, labelbottom=True, top=False)
            plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor')
            ax.tick_params(axis='y', which='both', left=False, labelleft=False)
            return hm

        hm1 = draw_heat_left(ax1, M_pos, "Positive transition advantage")
        hm2 = draw_heat_right(ax2, M_neg, "Negative transition advantage")

        # 共用色条
        cb = fig.colorbar(hm2.collections[0], cax=cax)
        cb.set_label("Advantage Scope")
        cb.ax.tick_params(labelsize=8)
        # 关键：隐藏色条外框与四周脊线
        cb.outline.set_visible(False)
        for spine in cb.ax.spines.values():
            spine.set_visible(False)
        cb.ax.set_frame_on(False)   # 双保险，关闭轴框

        # ========= 仅加粗描边标注最低/最高 15%（不改变底色亮度）=========
        def outline_extremes(ax, M, low_q=15.0, high_q=85.0, lw_low=1.6, lw_high=1.6, color_low='black', color_high='black'):
            low_thr  = np.nanpercentile(M, low_q)
            high_thr = np.nanpercentile(M, high_q)

            # 低 15%：粗描边
            Il, Jl = np.where(M <= low_thr)
            for i, j in zip(Il, Jl):
                ax.add_patch(plt.Rectangle((j, i), 1, 1,
                                        fill=False, facecolor='none',
                                        edgecolor=color_low, linewidth=lw_low,
                                        zorder=5, clip_on=True))
            # 高 15%：粗描边
            Ih, Jh = np.where(M >= high_thr)
            for i, j in zip(Ih, Jh):
                ax.add_patch(plt.Rectangle((j, i), 1, 1,
                                        fill=False, facecolor='none',
                                        edgecolor=color_high, linewidth=lw_high,
                                        zorder=5, clip_on=True))

        # 只加粗：用黑色边线（若想区分高/低，可把 color_low=cmap(0.0), color_high=cmap(1.0)）
        outline_extremes(ax1, M_pos, low_q=15.0, high_q=85.0, lw_low=1.8, lw_high=1.8, color_low='black', color_high='black')
        outline_extremes(ax2, M_neg, low_q=15.0, high_q=85.0, lw_low=1.8, lw_high=1.8, color_low='black', color_high='black')

        # 边距：左侧多留一些容纳衬线体 ylabels；上下压缩
        fig.subplots_adjust(left=0.23, right=0.985, top=0.92, bottom=0.16)

        # 保存
        out_path = os.path.join(out_dir, "final_transition_advantage.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        print(f"Saved: {out_path}")

class Space(abc.ABC):
    def __init__(self, thinking_step, thinking_helpness, label, kto_tag):
        super().__init__()
        self.thinking_step = thinking_step


        
        self.thinking_helpness = thinking_helpness
        self.label = label
        self.kto_tag = kto_tag
        # all the states
        self.states = ["start","framing", "retrieval", "categorization", 
                        "decomposition", "comparison", "analogy", 
                        "case_analysis", "chaining", "causal_reasoning", 
                        "synthesis", "explanation", "evaluation", 
                        "self_verification", "backtracking", "summarization", 
                        "stop"]
        self.state_to_index = {state: i for i, state in enumerate(self.states)}

        # 统计每个state出现的次数
        self.state_count = {state: 0 for state in self.states}
        total_span = 0
        for idx, step_sequence in enumerate(self.thinking_step):
            total_span += len(step_sequence)
            # print(f'step_sequence {idx} is {step_sequence}')
            for state in step_sequence:
                # print(isinstance(state, list))
                for item in state:
                    state_lower = item.lower()
                    if state_lower in self.state_count:
                        self.state_count[state_lower] += 1
                    else:
                        print(f"Warning: state '{state}' 不在定义的states中")
        print(f'total_span is {total_span}')
        print(f'state_count: {self.state_count}')


        self.transfer_matrix = self._transfer_analysis(weight_mod='helpness')['transition_matrix']
        self.transfer_matrix_with_em = self._compute_weight_em()



    # 检查state的合法性，如果不在states中，则报错
    def _assure_state(self, states):
        if any(state.lower() not in self.states for state in states):
            return False
        return True

    def _select_valid_state(self, states, ratio):
        assert len(states) == len(ratio)
        valid_states = []
        valid_ratio = []
        for state, r in zip(states, ratio):
            if state.lower() in self.states:
                valid_states.append(state.lower())
                valid_ratio.append(r)
            valid_ratio = [r / sum(valid_ratio) for r in valid_ratio]
        return valid_states, valid_ratio

    # def _count_single_step(self, step_sequence):
    def _compute_weight(self, mod, helpness_list):
        
        if mod == 'naive':
            weight = []
            for state in helpness_list:
                w = 1.0 / len(helpness_list)
                weight.append([w] * len(helpness_list))
        elif mod == 'helpness':
            # 使用helpness进行加权
            weight = []
            for state in helpness_list:
                try:
                    w_list = [w / sum(state) for w in state]
                except:
                    if sum(state) == 0:
                        w_list = [1.0 / len(state) for _ in state]
                    else:
                        raise ValueError(f"sum of w_list is {sum(w_list)} of {w_list} {helpness_list}")
                assert abs(sum(w_list) - 1.0) < 1e-9, f"sum of w_list is {sum(w_list)} of {w_list}"
                weight.append(w_list)
        
        return weight

    




    def _get_transition_candidates(self):

        # find valid samples
        transition_list = []

        for idx, step_sequence in enumerate(self.thinking_step):
            if not step_sequence:
                continue

            
            
            start_step = [self.state_to_index['start']]
            current_step = [self.state_to_index[state.lower().replace('explination', 'explanation')] for state in step_sequence[0]]
            transition_list.append((start_step, current_step))
            for i in range(len(step_sequence)):
                if i == len(step_sequence) - 1:
                    next_step = [self.state_to_index['stop']]
                else:
                    next_step = [self.state_to_index[state.lower().replace('explination', 'explanation')] for state in step_sequence[i + 1]]
                current_step = [self.state_to_index[state.lower().replace('explination', 'explanation')] for state in step_sequence[i]]

                transition_list.append((current_step, next_step))
        
        print(f'len of transition_list is {len(transition_list)}')

        return transition_list


    def _compute_weight_em(self):



        transition_list = self._get_transition_candidates()
        
        K = 17
        allowed = np.ones((K, K), dtype=bool)

        # Constraint 1: s0 -> s0 impossible
        allowed[:, 0] = False
        
        # Constraint 2: s16 absorbing: only s16->s16 allowed
        allowed[16, :] = False
        allowed[16, 16] = True

        P_em_c, alpha_post_em_c, C_em_c = fit_soft_em(
            obs=transition_list, K=K, allowed=allowed, max_iter=5, tol=1e-6, damping=0.6, rho_mode='uniform'
        )

        # print(f'P_em_c is {P_em_c}')

        return P_em_c

    def _count_state_transitions(self, weight_mod='helpness'):
        """
        统计状态转移次数
        Args:
            weight_mod: 加权模式
        Returns:
            transition_counts: 转移计数字典
        """
        
        
        # 初始化转移计数字典
        transition_counts = {}
        for from_state in self.states:
            transition_counts[from_state] = {}
            for to_state in self.states:
                transition_counts[from_state][to_state] = 0
        
        
        
        # 统计每个样本的状态转移
        for idx, step_sequence in enumerate(self.thinking_step):
            if not step_sequence:  # 跳过空序列
                continue
            
            # print(len(step_sequence), len(self.thinking_helpness[idx]))
            # print(step_sequence)
            # print(self.thinking_helpness[idx])
            weight = self._compute_weight(weight_mod, self.thinking_helpness[idx])

            # 处理第一步：从start到各个初始状态
            first_step = step_sequence[0]
            if isinstance(first_step, list):
                # 如果第一步包含多个状态，按比例分配
                num_states = len(first_step)
                ratio = weight[0]
                if not self._assure_state(first_step):
                    print(f"first_step {first_step} is not in states {self.states}")
                    first_step, ratio = self._select_valid_state(first_step, ratio)
                for j, state in enumerate(first_step):
                    transition_counts["start"][state.lower()] += ratio[j]
                    
                        
            
            
            # 处理后续步骤的转移
            for i in range(len(step_sequence) - 1):
                current_step = step_sequence[i]
                next_step = step_sequence[i + 1]
                
                current_ratio = weight[i]
                next_ratio = weight[i + 1]

                # 处理当前步骤（可能包含多个状态）
                current_states = current_step if isinstance(current_step, list) else [current_step]
                # 将explination转换为explanation
                current_states = [state.replace('explination', 'explanation') for state in current_states]
                next_states = next_step if isinstance(next_step, list) else [next_step]
                next_states = [state.replace('explination', 'explanation') for state in next_states]

                if not self._assure_state(current_states):
                    print(f"current_states {current_states} is not in states {self.states}")
                    current_states, current_ratio = self._select_valid_state(current_states, current_ratio)
                if not self._assure_state(next_states):
                    print(f"next_states {next_states} is not in states {self.states}")
                    next_states, next_ratio = self._select_valid_state(next_states, next_ratio)
                # 计算转移权重
                # weight = 1.0 / (len(current_states) * len(next_states))
                

                # 确保字母小写：

                for j, from_state in enumerate(current_states):
                    for k, to_state in enumerate(next_states):
                        transition_counts[from_state.lower()][to_state.lower()] += current_ratio[j] * next_ratio[k]
            
            # 处理最后一步到stop的转移
            last_step = step_sequence[-1]
            last_states = last_step if isinstance(last_step, list) else [last_step]
            last_ratio = weight[-1]
            
            if not self._assure_state(last_states):
                print(f"last_states {last_states} is not in states {self.states}")
                last_states, last_ratio = self._select_valid_state(last_states, last_ratio)
            for j, state in enumerate(last_states):
                transition_counts[state.lower()]["stop"] += last_ratio[j]
        
        return transition_counts


    # 添加平滑，避免转移概率为0
    def _compute_transition_matrix(self, transition_counts, smooth=0.00):
        """
        根据转移计数计算转移矩阵
        Args:
            transition_counts: 状态转移计数字典
        Returns:
            transition_matrix: numpy数组形式的转移矩阵
            state_to_index: 状态到索引的映射
        """

        # 这里需要注意，start -> start 严格为0， stop -> stop 严格为1，其余状态的转移概率需要平滑
        # 创建状态到索引的映射
        state_to_index = {state: i for i, state in enumerate(self.states)}


        matrix_size = len(self.states)
        
        # 初始化转移矩阵
        transition_matrix = np.zeros((matrix_size, matrix_size))

        # 严格表示！
        transition_matrix[state_to_index["start"]][state_to_index["start"]] = 0.0
        transition_matrix[state_to_index["stop"]][state_to_index["stop"]] = 1.0
        # 填充转移矩阵
        for from_state, to_states in transition_counts.items():
            from_idx = state_to_index[from_state]

            total_count = sum(to_states.values())
            
            if total_count > 0:
                for to_state, count in to_states.items():
                    to_idx = state_to_index[to_state]
                    transition_matrix[from_idx][to_idx] = (count + smooth) / (total_count + smooth * matrix_size)


                # 再归一化一下，减少波动
                # transition_matrix[from_dix]

        
        for from_idx in range(matrix_size):

            if from_idx == state_to_index["stop"]:
                transition_matrix[from_idx][from_idx] = 1.0
                transition_matrix[from_idx][:16] = 0.0
            else:
                transition_matrix[from_idx][state_to_index["start"]] = 0.0
                transition_matrix[from_idx][1:] = [p / sum(transition_matrix[from_idx][1:]) for p in transition_matrix[from_idx][1:]]
        # transition_matrix[from_idx] = [p / sum(transition_matrix[from_idx]) for p in transition_matrix[from_idx]]
            # print(f'sum of to-state {transition_matrix[from_idx]} is {sum(transition_matrix[from_idx])}')
        return transition_matrix, state_to_index



    def _transfer_analysis(self, weight_mod='helpness', smooth=0.01):
        """
        完整的状态转移分析
        Args:
            weight_mod: 加权模式，'naive'或'helpness'
            smooth: 平滑参数，避免转移概率为0
        Returns:
            analysis_result: 包含转移计数和转移矩阵的字典
        """
        # 统计状态转移次数
        transition_counts = self._count_state_transitions(weight_mod)
        
        # 计算转移矩阵（已包含转移概率）
        transition_matrix, state_to_index = self._compute_transition_matrix(transition_counts, smooth)
        
        return {
            'transition_counts': transition_counts,
            'transition_matrix': transition_matrix,
            'state_to_index': state_to_index
        }

    def compute_crf(self):
        pass







def construct_space(log:bool=True, em:bool=False):


    file_list_true_good = [
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_good_single_label.json',
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_good_single_label.json'
    ]
    file_list_true_bad = [
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_bad_single_label.json',
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_bad_single_label.json'
    ]
    file_list_false = [
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_false_no_thinking_true_annotation_convert_single_label.json',
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/thinking_false_no_thinking_true_annotation_convert_single_label.json'
    ]

    
    file_list_uncertain = [
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/uncertain_annotation_convert_single_label.json',
    '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/uncertain_annotation_convert_single_label.json']



    DATA_FLAG = 'ALL_NO_OOD'

    DATA_FLAG = os.getenv('DATA_FLAG')
    print(f'DATA_FLAG is {DATA_FLAG}')
    if DATA_FLAG == "POSITIVE":
        file_list = file_list_true_good + file_list_uncertain + file_list_false
        print(len(file_list))
    elif DATA_FLAG == "ALL":
        file_list = file_list_true_good + file_list_true_bad + file_list_uncertain + file_list_false
        print(len(file_list))
    elif DATA_FLAG == "POSITIVE_NO_OOD":
        file_list = file_list_true_good + file_list_false
        print(len(file_list))
    elif DATA_FLAG == "ALL_NO_OOD":
        file_list = file_list_true_good + file_list_true_bad + file_list_false
        print(len(file_list))
    else:
        file_list = file_list_true_good + file_list_true_bad + file_list_false



    # exit()
    thinking_step, thinking_helpness, label, kto_tag = [], [], [], []


 
    # 创建相应space
    pos = {"step": [], "helpness": [], "label": [], "kto": []}
    neg = {"step": [], "helpness": [], "label": [], "kto": []}


    thinking_step, thinking_helpness, label, kto_tag = [], [], [], []

    for file_path in file_list:
        tmp = load_json(file_path)
        thinking_step.extend(tmp[0])
        thinking_helpness.extend(tmp[1])
        label.extend(tmp[2])
        kto_tag.extend(tmp[3])



    for s, h, l, k in zip(thinking_step, thinking_helpness, label, kto_tag):
        bucket = pos if l > 7 else neg
        bucket["step"].append(s)
        bucket["helpness"].append(h)
        bucket["label"].append(l)
        bucket["kto"].append(k)


    print(len(pos["step"]), len(neg["step"]))
    # exit()
    positive_space = Space(pos["step"], pos["helpness"], pos["label"], pos["kto"])
    negative_space = Space(neg["step"], neg["helpness"], neg["label"], neg["kto"])
    global_space = Space(thinking_step, thinking_helpness, label, kto_tag)


    advantage = Advantage(global_space, positive_space, negative_space, log, em)
    return advantage


    print(advantage.compute_advantage(True))
    print(advantage.compute_advantage(False))


# def construct_scope():
#     file = '/oceanfs/xmwang_pkg/workspace/vllm_sampling/Final_training_data/consistence/top30_lenient_subset_2000_ranked_by_anchor_vs_file_a.jsonl'
    
#     thinking_step = []
#     thinking_helpness = []
#     label = []
#     kto_tag = []

#     with open(file, 'r') as f:
#         for line in f:
#             data = json.loads(line)
#             # print(data)
#             thinking_step.append(data['thinking_step'])
#             thinking_helpness.append(data['thinking_helpness'])
#             label.append(data['label'])
#             kto_tag.append(data['kto_tag'])

    

#     for s, h, l, k in zip(thinking_step, thinking_helpness, label, kto_tag):
#         bucket["step"].append(s)
#         bucket["helpness"].append(h)
#         bucket["label"].append(l)
#         bucket["kto"].append(k)


#     # exit()
#     positive_space = Space(thinking_step, thinking_helpness, label, kto_tag)


if __name__ == "__main__":





    adv = construct_space(em=True)
    # adv.print_w('/oceanfs/xmwang_pkg/workspace/vllm_sampling/adv_cal/tmp/mtrix')
    # adv.print_matrix('/oceanfs/xmwang_pkg/workspace/vllm_sampling/adv_cal/tmp/mtrix')   