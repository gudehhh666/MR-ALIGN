#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于Embedding的思维步骤标签合理性分析
分析thinking_seg片段与thinking_step标签的对应合理性
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class LabelReasonablenessAnalyzer:
    def __init__(self, data_path: str):
        """
        初始化分析器
        
        Args:
            data_path: JSONL数据文件路径
        """
        self.data_path = data_path
        self.data = []
        self.embeddings = None
        self.step_embeddings = {}
        
        # 定义思维步骤类型的语义描述
        self.step_descriptions = {
            "framing": "问题框架化和理解，明确问题范围和目标",
            "retrieval": "检索相关信息和知识，回忆已知事实",
            "self_verification": "自我验证和检查，确认信息准确性",
            "summarization": "总结和归纳信息，形成结论",
            "evaluation": "评估和判断，权衡不同选项",
            "synthesis": "综合分析，整合多个信息源",
            "comparison": "比较分析，对比不同选项或情况",
            "explanation": "解释说明，阐述原因或机制",
            "backtracking": "回溯思考，重新考虑之前的想法",
            "case_analysis": "案例分析，具体情况分析",
            "chaining": "链式推理，逻辑连接推导",
            "decomposition": "问题分解，拆分复杂问题",
            "causal_reasoning": "因果推理，分析原因结果关系",
            "categorization": "分类整理，归类信息"
        }
        
    def load_data(self) -> None:
        """加载JSONL数据"""
        print("正在加载数据...")
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                try:
                    data_item = json.loads(line.strip())
                    if 'thinking_seg' in data_item and 'thinking_step' in data_item:
                        self.data.append({
                            'line_idx': line_idx,
                            'segments': data_item['thinking_seg'],
                            'steps': data_item['thinking_step']
                        })
                except json.JSONDecodeError as e:
                    print(f"第{line_idx + 1}行JSON解析错误: {e}")
                    continue
                    
        print(f"成功加载 {len(self.data)} 条记录")
        
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        获取文本的embedding表示
        这里使用简化的方法，实际应用中可以使用预训练的embedding模型
        """
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            return model.encode(texts)
        except ImportError:
            print("未安装sentence-transformers，使用简化的TF-IDF方法")
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(max_features=300, stop_words='english')
            return vectorizer.fit_transform(texts).toarray()
    
    def analyze_label_consistency(self) -> Dict[str, Any]:
        """分析标签一致性"""
        print("正在分析标签一致性...")
        
        # 收集所有段落和对应的标签
        all_segments = []
        all_step_labels = []
        segment_to_steps = []
        
        for item in self.data:
            segments = item['segments']
            steps = item['steps']
            
            # 确保段落数和标签数一致
            min_len = min(len(segments), len(steps))
            for i in range(min_len):
                all_segments.append(segments[i])
                step_label = tuple(sorted(steps[i]))  # 标准化标签顺序
                all_step_labels.append(step_label)
                segment_to_steps.append(step_label)
        
        # 获取段落的embedding
        print("正在计算文本embeddings...")
        segment_embeddings = self.get_embeddings(all_segments)
        
        # 分析每种标签组合的内部一致性
        label_consistency = {}
        unique_labels = list(set(all_step_labels))
        
        for label in unique_labels:
            if len(label) == 0:
                continue
                
            # 找到具有相同标签的所有段落
            label_indices = [i for i, l in enumerate(all_step_labels) if l == label]
            if len(label_indices) < 2:
                continue
                
            # 计算这些段落embedding的相似性
            label_embeddings = segment_embeddings[label_indices]
            similarities = cosine_similarity(label_embeddings)
            
            # 计算平均相似性（排除对角线）
            mask = np.ones_like(similarities, dtype=bool)
            np.fill_diagonal(mask, False)
            avg_similarity = similarities[mask].mean()
            
            label_consistency[label] = {
                'count': len(label_indices),
                'avg_internal_similarity': avg_similarity,
                'std_similarity': similarities[mask].std()
            }
        
        return {
            'segment_embeddings': segment_embeddings,
            'all_step_labels': all_step_labels,
            'label_consistency': label_consistency,
            'all_segments': all_segments
        }
    
    def analyze_cross_label_similarity(self, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """分析不同标签之间的相似性"""
        print("正在分析跨标签相似性...")
        
        segment_embeddings = analysis_result['segment_embeddings']
        all_step_labels = analysis_result['all_step_labels']
        
        # 计算每种标签的中心embedding
        unique_labels = list(set(all_step_labels))
        label_centers = {}
        
        for label in unique_labels:
            if len(label) == 0:
                continue
            label_indices = [i for i, l in enumerate(all_step_labels) if l == label]
            if len(label_indices) > 0:
                label_centers[label] = segment_embeddings[label_indices].mean(axis=0)
        
        # 计算标签间的相似性矩阵
        labels_list = list(label_centers.keys())
        n_labels = len(labels_list)
        similarity_matrix = np.zeros((n_labels, n_labels))
        
        for i, label1 in enumerate(labels_list):
            for j, label2 in enumerate(labels_list):
                if i != j:
                    sim = cosine_similarity([label_centers[label1]], [label_centers[label2]])[0][0]
                    similarity_matrix[i][j] = sim
                else:
                    similarity_matrix[i][j] = 1.0
        
        return {
            'labels_list': labels_list,
            'similarity_matrix': similarity_matrix,
            'label_centers': label_centers
        }
    
    def detect_mislabeled_segments(self, analysis_result: Dict[str, Any], 
                                 cross_label_result: Dict[str, Any],
                                 threshold: float = 0.3) -> List[Dict[str, Any]]:
        """检测可能错误标注的段落"""
        print("正在检测可能的错误标注...")
        
        segment_embeddings = analysis_result['segment_embeddings']
        all_step_labels = analysis_result['all_step_labels']
        all_segments = analysis_result['all_segments']
        label_centers = cross_label_result['label_centers']
        
        mislabeled_candidates = []
        
        for i, (segment, current_label) in enumerate(zip(all_segments, all_step_labels)):
            if current_label not in label_centers:
                continue
                
            current_embedding = segment_embeddings[i]
            current_similarity = cosine_similarity([current_embedding], 
                                                 [label_centers[current_label]])[0][0]
            
            # 找到与当前段落最相似的标签
            best_label = None
            best_similarity = -1
            
            for label, center in label_centers.items():
                sim = cosine_similarity([current_embedding], [center])[0][0]
                if sim > best_similarity:
                    best_similarity = sim
                    best_label = label
            
            # 如果最佳标签不是当前标签，且差异显著
            if (best_label != current_label and 
                best_similarity - current_similarity > threshold):
                
                mislabeled_candidates.append({
                    'segment_index': i,
                    'segment_text': segment[:200] + '...' if len(segment) > 200 else segment,
                    'current_label': current_label,
                    'suggested_label': best_label,
                    'current_similarity': current_similarity,
                    'suggested_similarity': best_similarity,
                    'confidence': best_similarity - current_similarity
                })
        
        # 按置信度排序
        mislabeled_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        
        return mislabeled_candidates
    
    def visualize_results(self, analysis_result: Dict[str, Any], 
                         cross_label_result: Dict[str, Any],
                         output_dir: str = './') -> None:
        """可视化分析结果"""
        print("正在生成可视化图表...")
        
        # 1. 标签一致性分析图
        label_consistency = analysis_result['label_consistency']
        
        if label_consistency:
            labels = []
            similarities = []
            counts = []
            
            for label, stats in label_consistency.items():
                if stats['count'] >= 5:  # 只显示出现次数较多的标签
                    labels.append(' + '.join(label))
                    similarities.append(stats['avg_internal_similarity'])
                    counts.append(stats['count'])
            
            # 创建标签一致性图
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 内部一致性柱状图
            bars = ax1.bar(range(len(labels)), similarities, color='skyblue')
            ax1.set_xlabel('标签组合')
            ax1.set_ylabel('平均内部相似度')
            ax1.set_title('各标签组合的内部一致性')
            ax1.set_xticks(range(len(labels)))
            ax1.set_xticklabels(labels, rotation=45, ha='right')
            
            # 添加数值标签
            for bar, sim in zip(bars, similarities):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{sim:.3f}', ha='center', va='bottom')
            
            # 标签频次分布
            ax2.bar(range(len(labels)), counts, color='lightcoral')
            ax2.set_xlabel('标签组合')
            ax2.set_ylabel('出现次数')
            ax2.set_title('标签组合频次分布')
            ax2.set_xticks(range(len(labels)))
            ax2.set_xticklabels(labels, rotation=45, ha='right')
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/label_consistency_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 2. 跨标签相似性热力图
        similarity_matrix = cross_label_result['similarity_matrix']
        labels_list = cross_label_result['labels_list']
        
        if len(labels_list) > 1:
            # 只显示前20个最常见的标签
            top_labels = sorted(labels_list, key=lambda x: sum(1 for l in analysis_result['all_step_labels'] if l == x), reverse=True)[:20]
            
            if len(top_labels) > 1:
                # 创建子矩阵
                label_to_idx = {label: i for i, label in enumerate(labels_list)}
                top_indices = [label_to_idx[label] for label in top_labels if label in label_to_idx]
                
                if len(top_indices) > 1:
                    sub_matrix = similarity_matrix[np.ix_(top_indices, top_indices)]
                    
                    plt.figure(figsize=(12, 10))
                    sns.heatmap(sub_matrix, 
                               xticklabels=[' + '.join(label) for label in top_labels],
                               yticklabels=[' + '.join(label) for label in top_labels],
                               annot=True, fmt='.3f', cmap='RdYlBu_r')
                    plt.title('标签间相似性热力图（前20个常见标签）')
                    plt.xticks(rotation=45, ha='right')
                    plt.yticks(rotation=0)
                    plt.tight_layout()
                    plt.savefig(f'{output_dir}/cross_label_similarity_heatmap.png', dpi=300, bbox_inches='tight')
                    plt.show()
        
        # 3. 使用t-SNE进行降维可视化
        segment_embeddings = analysis_result['segment_embeddings']
        all_step_labels = analysis_result['all_step_labels']
        
        # 只使用前1000个样本进行可视化（避免计算时间过长）
        n_samples = min(1000, len(segment_embeddings))
        sample_indices = np.random.choice(len(segment_embeddings), n_samples, replace=False)
        
        sample_embeddings = segment_embeddings[sample_indices]
        sample_labels = [all_step_labels[i] for i in sample_indices]
        
        # t-SNE降维
        print("正在进行t-SNE降维可视化...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = tsne.fit_transform(sample_embeddings)
        
        # 为最常见的标签分配颜色
        unique_labels = list(set(sample_labels))
        label_counts = Counter(sample_labels)
        top_labels = [label for label, count in label_counts.most_common(10)]
        
        plt.figure(figsize=(12, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, len(top_labels)))
        
        for i, label in enumerate(top_labels):
            mask = [l == label for l in sample_labels]
            if any(mask):
                plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                           c=[colors[i]], label=' + '.join(label), alpha=0.6, s=20)
        
        # 其他标签用灰色显示
        other_mask = [l not in top_labels for l in sample_labels]
        if any(other_mask):
            plt.scatter(embeddings_2d[other_mask, 0], embeddings_2d[other_mask, 1], 
                       c='gray', label='其他标签', alpha=0.3, s=10)
        
        plt.title('思维段落的t-SNE可视化（按标签着色）')
        plt.xlabel('t-SNE维度1')
        plt.ylabel('t-SNE维度2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/tsne_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self, analysis_result: Dict[str, Any],
                       cross_label_result: Dict[str, Any],
                       mislabeled_segments: List[Dict[str, Any]],
                       output_path: str = './analysis_report.txt') -> None:
        """生成分析报告"""
        print("正在生成分析报告...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("思维步骤标签合理性分析报告\n")
            f.write("=" * 50 + "\n\n")
            
            # 基本统计信息
            f.write("1. 数据基本信息\n")
            f.write("-" * 20 + "\n")
            f.write(f"总记录数: {len(self.data)}\n")
            f.write(f"总段落数: {len(analysis_result['all_segments'])}\n")
            
            # 标签分布统计
            label_counts = Counter(analysis_result['all_step_labels'])
            f.write(f"唯一标签组合数: {len(label_counts)}\n")
            f.write(f"最常见的10个标签组合:\n")
            for label, count in label_counts.most_common(10):
                f.write(f"  {' + '.join(label)}: {count}次\n")
            f.write("\n")
            
            # 标签一致性分析
            f.write("2. 标签内部一致性分析\n")
            f.write("-" * 20 + "\n")
            label_consistency = analysis_result['label_consistency']
            
            # 按一致性排序
            consistency_sorted = sorted(label_consistency.items(), 
                                      key=lambda x: x[1]['avg_internal_similarity'], 
                                      reverse=True)
            
            f.write("内部一致性最高的10个标签组合:\n")
            for label, stats in consistency_sorted[:10]:
                if stats['count'] >= 3:
                    f.write(f"  {' + '.join(label)}: 相似度={stats['avg_internal_similarity']:.3f}, "
                           f"出现{stats['count']}次\n")
            
            f.write("\n内部一致性最低的10个标签组合:\n")
            for label, stats in consistency_sorted[-10:]:
                if stats['count'] >= 3:
                    f.write(f"  {' + '.join(label)}: 相似度={stats['avg_internal_similarity']:.3f}, "
                           f"出现{stats['count']}次\n")
            f.write("\n")
            
            # 可能的错误标注
            f.write("3. 可能的错误标注分析\n")
            f.write("-" * 20 + "\n")
            f.write(f"检测到 {len(mislabeled_segments)} 个可能错误标注的段落\n\n")
            
            f.write("置信度最高的10个疑似错误标注:\n")
            for i, item in enumerate(mislabeled_segments[:10]):
                f.write(f"\n{i+1}. 置信度: {item['confidence']:.3f}\n")
                f.write(f"   当前标签: {' + '.join(item['current_label'])}\n")
                f.write(f"   建议标签: {' + '.join(item['suggested_label'])}\n")
                f.write(f"   段落内容: {item['segment_text']}\n")
            
            # 标签合理性总结
            f.write("\n4. 标签合理性总结\n")
            f.write("-" * 20 + "\n")
            
            # 计算整体统计
            all_similarities = [stats['avg_internal_similarity'] 
                              for stats in label_consistency.values() 
                              if stats['count'] >= 3]
            
            if all_similarities:
                avg_consistency = np.mean(all_similarities)
                std_consistency = np.std(all_similarities)
                
                f.write(f"整体标签一致性评分: {avg_consistency:.3f} ± {std_consistency:.3f}\n")
                
                if avg_consistency > 0.7:
                    f.write("评价: 标签质量较高，大部分标签与内容匹配良好\n")
                elif avg_consistency > 0.5:
                    f.write("评价: 标签质量中等，存在一定改进空间\n")
                else:
                    f.write("评价: 标签质量较低，建议重新审视标注策略\n")
            
            # 改进建议
            f.write("\n5. 改进建议\n")
            f.write("-" * 20 + "\n")
            f.write("基于分析结果，建议:\n")
            f.write("1. 关注内部一致性较低的标签组合，检查标注标准\n")
            f.write("2. 审查置信度较高的疑似错误标注\n")
            f.write("3. 考虑合并语义相近的标签组合\n")
            f.write("4. 为标注人员提供更清晰的标注指南\n")
            f.write("5. 建立标注质量控制机制\n")
        
        print(f"分析报告已保存到: {output_path}")
    
    def run_full_analysis(self, output_dir: str = './') -> None:
        """运行完整的分析流程"""
        print("开始完整的标签合理性分析...")
        
        # 1. 加载数据
        self.load_data()
        
        if not self.data:
            print("错误: 没有有效的数据")
            return
        
        # 2. 分析标签一致性
        analysis_result = self.analyze_label_consistency()
        
        # 3. 分析跨标签相似性
        cross_label_result = self.analyze_cross_label_similarity(analysis_result)
        
        # 4. 检测可能的错误标注
        mislabeled_segments = self.detect_mislabeled_segments(
            analysis_result, cross_label_result, threshold=0.2
        )
        
        # 5. 生成可视化图表
        self.visualize_results(analysis_result, cross_label_result, output_dir)
        
        # 6. 生成分析报告
        self.generate_report(
            analysis_result, cross_label_result, mislabeled_segments,
            f'{output_dir}/analysis_report.txt'
        )
        
        # 7. 保存详细结果
        detailed_results = {
            'basic_stats': {
                'total_records': len(self.data),
                'total_segments': len(analysis_result['all_segments']),
                'unique_labels': len(set(analysis_result['all_step_labels']))
            },
            'label_consistency': analysis_result['label_consistency'],
            'mislabeled_candidates': mislabeled_segments[:50]  # 保存前50个
        }
        
        with open(f'{output_dir}/detailed_results.json', 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, ensure_ascii=False, indent=2, default=str)
        
        print("分析完成！")
        print(f"结果保存在: {output_dir}")
        print(f"- 分析报告: {output_dir}/analysis_report.txt")
        print(f"- 详细结果: {output_dir}/detailed_results.json")
        print(f"- 可视化图表: {output_dir}/*.png")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Label reasonableness analysis")
    parser.add_argument("--data", default="global_space.jsonl", help="Input JSONL file")
    parser.add_argument("--out", default="analysis_results", help="Output directory")
    args = parser.parse_args()

    import os
    os.makedirs(args.out, exist_ok=True)

    analyzer = LabelReasonablenessAnalyzer(args.data)
    analyzer.run_full_analysis(args.out)


if __name__ == "__main__":
    main()
