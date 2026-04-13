import abc
from dataclasses import dataclass
import json
import torch
import numpy as np
import os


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
    def __init__(self, global_space: 'Space', positive_space: 'Space', negative_space: 'Space', log:bool=True) -> None:
        super().__init__()
        self.global_space = global_space
        self.positive_space = positive_space
        self.negative_space = negative_space
        assert global_space.transfer_result['state_to_index'] == positive_space.transfer_result['state_to_index'] == negative_space.transfer_result['state_to_index']
        self.state_to_index = global_space.transfer_result['state_to_index']

        self.chosen_transfer = self.compute_advantage(True, log)
        self.rejected_transfer = self.compute_advantage(False, log)


    
    def compute_advantage(self, tag: bool, log:bool=True):

        if tag == True:
            space = self.positive_space
        else:
            space = self.negative_space

        transfer_result = space.transfer_result
        global_transfer_result = self.global_space.transfer_result


        # 每个元素遵循log（transfer_result）-log（global_transfer_result）
        w = transfer_result['transition_matrix']
        global_w = global_transfer_result['transition_matrix']


        # w 如果是0，则加一个很小的数
        # w = numpy.where(w == 0, 1e-10, w)
        # global_w = numpy.where(global_w == 0, 1e-10, global_w)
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
        
        # w  = numpy.divide(w, global_w)

        

        return w
    
    def print_w(self, out_dir):
        import matplotlib.pyplot as plt
        import seaborn as sns

        os.makedirs(out_dir, exist_ok=True)

        state_names = list(self.state_to_index.keys())
        w_positive = self.positive_space.transfer_result['transition_matrix']
        w_negative = self.negative_space.transfer_result['transition_matrix']
        w_global = self.global_space.transfer_result['transition_matrix']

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

        w_positive = self.compute_advantage(True)
        w_negative = self.compute_advantage(False)
        print('w_positive', w_positive)
        print('=========================================')
        print('w_negative', w_negative)
        state_names = list(self.state_to_index.keys())

        # 计算两个矩阵的全局最小值和最大值，确保热力图刻度一致
        vmin = min(w_positive.min(), w_negative.min())
        vmax = max(w_positive.max(), w_negative.max())

        # 绘制正样本优势矩阵热力图
        plt.figure(figsize=(12, 10))
        sns.heatmap(w_positive, xticklabels=state_names, 
                    yticklabels=state_names, cmap='coolwarm', 
                    annot=False, vmin=vmin, vmax=vmax, cbar=True)
        plt.title("Positive Advantage Matrix")
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "positive_advantage_matrix.png"))
        plt.close()

        # 绘制负样本优势矩阵热力图
        plt.figure(figsize=(12, 10))
        sns.heatmap(w_negative, xticklabels=state_names, 
                    yticklabels=state_names, cmap='coolwarm', annot=False, vmin=vmin, vmax=vmax, cbar=True)
        plt.title("Negative Advantage Matrix")
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "negative_advantage_matrix.png"))
        plt.close()
        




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

        self.transfer_result = self._transfer_analysis(weight_mod='naive')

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

        
    def _count_state_transitions(self, weight_mod='naive'):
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
    def _compute_transition_matrix(self, transition_counts, smooth=0.01):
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
        transition_matrix = numpy.zeros((matrix_size, matrix_size))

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
                transition_matrix[from_idx] = [p / sum(transition_matrix[from_idx]) for p in transition_matrix[from_idx]]
            # print(f'sum of to-state {transition_matrix[from_idx]} is {sum(transition_matrix[from_idx])}')
        return transition_matrix, state_to_index



    def _transfer_analysis(self, weight_mod='naive', smooth=0.01):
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







def construct_space(log:bool=True):

    file_list = ['/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/ready/thinking_ready.json',
               ]
    file_list_2 = [ '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_false_no_thinking_true_annotation_convert.json',
                '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert.json']


    thinking_step, thinking_helpness, label, kto_tag = [], [], [], []

    for file_path in file_list:
        tmp = load_json(file_path)
        thinking_step.extend(tmp[0])
        thinking_helpness.extend(tmp[1])
        label.extend(tmp[2])
        kto_tag.extend(tmp[3])
 
    # 创建相应space
    pos = {"step": [], "helpness": [], "label": [], "kto": []}
    neg = {"step": [], "helpness": [], "label": [], "kto": []}

    for s, h, l, k in zip(thinking_step, thinking_helpness, label, kto_tag):
        bucket = pos if k > 7.5 else neg
        bucket["step"].append(s)
        bucket["helpness"].append(h)
        bucket["label"].append(l)
        bucket["kto"].append(k)




    thinking_step, thinking_helpness, label, kto_tag = [], [], [], []

    for file_path in file_list_2:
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


    # print(len(pos["step"]), len(neg["step"]))
    # exit()
    positive_space = Space(pos["step"], pos["helpness"], pos["label"], pos["kto"])
    negative_space = Space(neg["step"], neg["helpness"], neg["label"], neg["kto"])
    global_space = Space(thinking_step, thinking_helpness, label, kto_tag)

# # 使用示例
# print("=== 全局状态转移分析 ===")
# global_analysis = global_space._transfer_analysis(weight_mod='helpness')
# transition_matrix = global_analysis['transition_matrix']
# state_to_index = global_analysis['state_to_index']

# # 显示从start状态的转移概率


# for state_start in state_to_index.keys():
#     start_idx = state_to_index[state_start]
#     print(f'Global: from {state_start}')

#     for state_end, idx in state_to_index.items():
#         prob = transition_matrix[start_idx][idx]
#         # if prob > 0:
#         print(f"  {state_start} -> {state_end}: {prob:.4f}")
#     print('--------------------------------')
# # start_idx = state_to_index['start']
# # print("转移概率示例（start状态）:")
# # for state, idx in state_to_index.items():
# #     prob = transition_matrix[start_idx][idx]
# #     if prob > 0:
# #         print(f"  start -> {state}: {prob:.4f}")

# print("\n=== 正样本状态转移分析 ===")
# positive_analysis = positive_space._transfer_analysis(weight_mod='helpness')
# pos_matrix = positive_analysis['transition_matrix']
# pos_state_to_index = positive_analysis['state_to_index']

# start_idx_pos = pos_state_to_index['start']
# print("转移概率示例（start状态）:")
# for state, idx in pos_state_to_index.items():
#     prob = pos_matrix[start_idx_pos][idx]
#     if prob > 0:
#         print(f"  start -> {state}: {prob:.4f}")

# print("\n=== 负样本状态转移分析 ===")
# negative_analysis = negative_space._transfer_analysis(weight_mod='helpness')
# neg_matrix = negative_analysis['transition_matrix']
# neg_state_to_index = negative_analysis['state_to_index']

# start_idx_neg = neg_state_to_index['start']
# print("转移概率示例（start状态）:")
# for state, idx in neg_state_to_index.items():
#     prob = neg_matrix[start_idx_neg][idx]
#     if prob > 0:
#         print(f"  start -> {state}: {prob:.4f}")

# 也可以使用naive模式进行分析
# naive_analysis = global_space._transfer_analysis(weight_mod='naive')



    advantage = Advantage(global_space, positive_space, negative_space, log)
    return advantage
    print(advantage.compute_advantage(True))
    print(advantage.compute_advantage(False))


if __name__ == "__main__":
    adv = construct_space()
    adv.print_w('/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/mtrix')
    adv.print_matrix('/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/mtrix')   