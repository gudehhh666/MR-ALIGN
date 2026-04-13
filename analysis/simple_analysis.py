#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版标签合理性分析 - 使用TF-IDF而非预训练embedding
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from collections import Counter, defaultdict
import os
import warnings
warnings.filterwarnings('ignore')

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class SimpleLabelAnalyzer:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.data = []
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words='english', 
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
    def load_data(self, max_samples: int = 6000) -> None:
        """Load data with sample limit to improve processing speed"""
        print("Loading data...")
        count = 0
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                if count >= max_samples:
                    break
                try:
                    data_item = json.loads(line.strip())
                    if 'thinking_seg' in data_item and 'thinking_step' in data_item:
                        self.data.append({
                            'line_idx': line_idx,
                            'segments': data_item['thinking_seg'],
                            'steps': data_item['thinking_step']
                        })
                        count += 1
                except json.JSONDecodeError as e:
                    continue
                    
        print(f"Successfully loaded {len(self.data)} records")
    
    def prepare_analysis_data(self) -> Tuple[List[str], List[tuple], List[int]]:
        """准备分析数据"""
        all_segments = []
        all_step_labels = []
        segment_indices = []
        
        for item_idx, item in enumerate(self.data):
            segments = item['segments']
            steps = item['steps']
            
            min_len = min(len(segments), len(steps))
            for i in range(min_len):
                all_segments.append(segments[i])
                step_label = tuple(sorted(steps[i]))
                all_step_labels.append(step_label)
                segment_indices.append(item_idx)
        
        return all_segments, all_step_labels, segment_indices
    
    def analyze_label_quality(self) -> Dict[str, Any]:
        """Analyze label quality"""
        print("Analyzing label quality...")
        
        all_segments, all_step_labels, segment_indices = self.prepare_analysis_data()
        
        # Calculate TF-IDF features
        print("Computing TF-IDF features...")
        tfidf_matrix = self.vectorizer.fit_transform(all_segments)
        
        # Analyze internal consistency of each label
        label_stats = {}
        unique_labels = list(set(all_step_labels))
        
        for label in unique_labels:
            if len(label) == 0:
                continue
                
            # Find segments with the same label
            label_indices = [i for i, l in enumerate(all_step_labels) if l == label]
            if len(label_indices) < 2:
                continue
            
            # Calculate internal similarity
            label_vectors = tfidf_matrix[label_indices]
            similarities = cosine_similarity(label_vectors)
            
            # Exclude diagonal elements
            mask = np.ones_like(similarities, dtype=bool)
            np.fill_diagonal(mask, False)
            
            if mask.sum() > 0:
                avg_similarity = similarities[mask].mean()
                std_similarity = similarities[mask].std()
                
                label_stats[label] = {
                    'count': len(label_indices),
                    'avg_internal_similarity': avg_similarity,
                    'std_similarity': std_similarity,
                    'sample_texts': [all_segments[i][:100] + '...' if len(all_segments[i]) > 100 
                                   else all_segments[i] for i in label_indices[:3]]
                }
        
        return {
            'tfidf_matrix': tfidf_matrix,
            'all_segments': all_segments,
            'all_step_labels': all_step_labels,
            'label_stats': label_stats
        }
    
    def find_inconsistent_labels(self, analysis_data: Dict[str, Any], 
                                threshold: float = 0.3) -> List[Dict[str, Any]]:
        """Find labels with low internal consistency"""
        label_stats = analysis_data['label_stats']
        
        inconsistent_labels = []
        for label, stats in label_stats.items():
            if (stats['count'] >= 5 and 
                stats['avg_internal_similarity'] < threshold):
                inconsistent_labels.append({
                    'label': ' + '.join(label),
                    'count': stats['count'],
                    'avg_similarity': stats['avg_internal_similarity'],
                    'std_similarity': stats['std_similarity'],
                    'sample_texts': stats['sample_texts']
                })
        
        # Sort by similarity
        inconsistent_labels.sort(key=lambda x: x['avg_similarity'])
        return inconsistent_labels
    
    def analyze_label_confusion(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze label confusion between different labels"""
        print("Analyzing label confusion...")
        
        tfidf_matrix = analysis_data['tfidf_matrix']
        all_step_labels = analysis_data['all_step_labels']
        
        # Calculate label centers
        unique_labels = list(set(all_step_labels))
        label_centers = {}
        
        for label in unique_labels:
            if len(label) == 0:
                continue
            label_indices = [i for i, l in enumerate(all_step_labels) if l == label]
            if len(label_indices) > 0:
                label_centers[label] = tfidf_matrix[label_indices].mean(axis=0).A1
        
        # Calculate inter-label similarity
        confusion_pairs = []
        labels_list = list(label_centers.keys())
        
        for i, label1 in enumerate(labels_list):
            for j, label2 in enumerate(labels_list[i+1:], i+1):
                sim = cosine_similarity([label_centers[label1]], [label_centers[label2]])[0][0]
                if sim > 0.5:  # High similarity label pairs
                    confusion_pairs.append({
                        'label1': ' + '.join(label1),
                        'label2': ' + '.join(label2),
                        'similarity': sim,
                        'count1': sum(1 for l in all_step_labels if l == label1),
                        'count2': sum(1 for l in all_step_labels if l == label2)
                    })
        
        confusion_pairs.sort(key=lambda x: x['similarity'], reverse=True)
        return confusion_pairs
    
    def generate_visualizations(self, analysis_data: Dict[str, Any], 
                               output_dir: str) -> None:
        """Generate visualization charts"""
        print("Generating visualization charts...")
        
        label_stats = analysis_data['label_stats']
        
        # 1. Label consistency distribution chart
        if label_stats:
            # Filter labels with sufficient occurrences
            filtered_stats = {k: v for k, v in label_stats.items() if v['count'] >= 5}
            
            if filtered_stats:
                labels = [' + '.join(k) for k in filtered_stats.keys()]
                similarities = [v['avg_internal_similarity'] for v in filtered_stats.values()]
                counts = [v['count'] for v in filtered_stats.values()]
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                
                # Consistency bar chart
                bars = ax1.bar(range(len(labels)), similarities, color='skyblue', alpha=0.7)
                ax1.set_xlabel('Label Combinations')
                ax1.set_ylabel('Average Internal Similarity')
                ax1.set_title('Label Internal Consistency Analysis')
                ax1.set_xticks(range(len(labels)))
                ax1.set_xticklabels(labels, rotation=45, ha='right')
                ax1.axhline(y=0.3, color='red', linestyle='--', alpha=0.7, label='Low Consistency Threshold')
                ax1.legend()
                
                # Frequency distribution
                ax2.bar(range(len(labels)), counts, color='lightcoral', alpha=0.7)
                ax2.set_xlabel('Label Combinations')
                ax2.set_ylabel('Occurrence Count')
                ax2.set_title('Label Usage Frequency Distribution')
                ax2.set_xticks(range(len(labels)))
                ax2.set_xticklabels(labels, rotation=45, ha='right')
                
                plt.tight_layout()
                plt.savefig(f'{output_dir}/label_consistency_simple.png', dpi=300, bbox_inches='tight')
                plt.show()
        
        # 2. Label consistency scatter plot
        if label_stats:
            similarities = [v['avg_internal_similarity'] for v in label_stats.values()]
            counts = [v['count'] for v in label_stats.values()]
            labels = [' + '.join(k) for k in label_stats.keys()]
            
            plt.figure(figsize=(10, 6))
            scatter = plt.scatter(counts, similarities, alpha=0.6, s=50)
            plt.xlabel('Label Occurrence Count')
            plt.ylabel('Average Internal Similarity')
            plt.title('Label Consistency vs Frequency Relationship')
            plt.axhline(y=0.3, color='red', linestyle='--', alpha=0.7, label='Low Consistency Threshold')
            plt.legend()
            
            # Annotate some points
            for i, (count, sim, label) in enumerate(zip(counts, similarities, labels)):
                if count > 20 or sim < 0.2:
                    plt.annotate(label, (count, sim), xytext=(5, 5), 
                               textcoords='offset points', fontsize=8, alpha=0.7)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/consistency_scatter.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_simple_report(self, analysis_data: Dict[str, Any],
                              inconsistent_labels: List[Dict[str, Any]],
                              confusion_pairs: List[Dict[str, Any]],
                              output_path: str) -> None:
        """Generate simplified analysis report"""
        print("Generating analysis report...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("Thinking Step Label Reasonableness Analysis Report (Simplified)\n")
            f.write("=" * 60 + "\n\n")
            
            # Basic statistics
            f.write("1. Basic Statistics\n")
            f.write("-" * 20 + "\n")
            f.write(f"Analyzed records: {len(self.data)}\n")
            f.write(f"Total segments: {len(analysis_data['all_segments'])}\n")
            f.write(f"Unique label combinations: {len(analysis_data['label_stats'])}\n\n")
            
            # Label distribution
            label_counts = Counter(analysis_data['all_step_labels'])
            f.write("Top 15 most common label combinations:\n")
            for label, count in label_counts.most_common(15):
                f.write(f"  {' + '.join(label)}: {count} occurrences\n")
            f.write("\n")
            
            # Consistency analysis
            f.write("2. Label Consistency Analysis\n")
            f.write("-" * 20 + "\n")
            
            # High consistency labels
            high_consistency = sorted(
                [(k, v) for k, v in analysis_data['label_stats'].items() 
                 if v['count'] >= 5 and v['avg_internal_similarity'] > 0.5],
                key=lambda x: x[1]['avg_internal_similarity'], reverse=True
            )
            
            f.write("High consistency labels (similarity > 0.5, occurrences >= 5):\n")
            for label, stats in high_consistency[:10]:
                f.write(f"  {' + '.join(label)}: similarity={stats['avg_internal_similarity']:.3f}, "
                       f"{stats['count']} occurrences\n")
            f.write("\n")
            
            # Low consistency labels
            f.write("3. Low Consistency Label Analysis\n")
            f.write("-" * 20 + "\n")
            f.write(f"Found {len(inconsistent_labels)} label combinations with low internal consistency:\n\n")
            
            for i, item in enumerate(inconsistent_labels[:10]):
                f.write(f"{i+1}. {item['label']}\n")
                f.write(f"   出现次数: {item['count']}\n")
                f.write(f"   平均相似度: {item['avg_similarity']:.3f}\n")
                f.write(f"   示例文本:\n")
                for j, text in enumerate(item['sample_texts'][:2]):
                    f.write(f"     {j+1}) {text}\n")
                f.write("\n")
            
            # 标签混淆分析
            f.write("4. 标签混淆分析\n")
            f.write("-" * 20 + "\n")
            f.write(f"发现 {len(confusion_pairs)} 对相似标签组合:\n\n")
            
            for i, pair in enumerate(confusion_pairs):
                f.write(f"{i+1}. '{pair['label1']}' vs '{pair['label2']}'\n")
                f.write(f"   相似度: {pair['similarity']:.3f}\n")
                f.write(f"   出现次数: {pair['count1']} vs {pair['count2']}\n\n")
            
            # 总结和建议
            f.write("5. 总结和建议\n")
            f.write("-" * 20 + "\n")
            
            # 计算整体质量指标
            all_similarities = [stats['avg_internal_similarity'] 
                              for stats in analysis_data['label_stats'].values() 
                              if stats['count'] >= 3]
            
            if all_similarities:
                avg_quality = np.mean(all_similarities)
                f.write(f"整体标签质量评分: {avg_quality:.3f}\n")
                
                if avg_quality > 0.4:
                    f.write("评价: 标签质量总体良好\n")
                elif avg_quality > 0.25:
                    f.write("评价: 标签质量中等，有改进空间\n")
                else:
                    f.write("评价: 标签质量较低，建议重新审视\n")
            
            f.write("\n改进建议:\n")
            f.write("1. 重点关注低一致性标签，检查标注标准是否清晰\n")
            f.write("2. 考虑合并语义相近的标签组合\n")
            f.write("3. 为标注人员提供更详细的标注指南和示例\n")
            f.write("4. 建立标注质量控制和一致性检查机制\n")
            f.write("5. 定期进行标注员之间的一致性评估\n")
    
    def run_analysis(self, output_dir: str = './analysis_results') -> None:
        """运行完整分析"""
        print("开始标签合理性分析...")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 加载数据
        self.load_data(max_samples=6000)  # 限制样本数量
        
        if not self.data:
            print("错误: 没有有效数据")
            return
        
        # 分析标签质量
        analysis_data = self.analyze_label_quality()
        
        # 找出问题标签
        inconsistent_labels = self.find_inconsistent_labels(analysis_data)
        
        # 分析标签混淆
        confusion_pairs = self.analyze_label_confusion(analysis_data)
        
        # 生成可视化
        self.generate_visualizations(analysis_data, output_dir)
        
        # 生成报告
        self.generate_simple_report(
            analysis_data, inconsistent_labels, confusion_pairs,
            f'{output_dir}/simple_analysis_report.txt'
        )
        
        # 保存详细结果
        results = {
            'inconsistent_labels': inconsistent_labels,
            'confusion_pairs': confusion_pairs[:50],
            'basic_stats': {
                'total_records': len(self.data),
                'total_segments': len(analysis_data['all_segments']),
                'unique_labels': len(analysis_data['label_stats'])
            }
        }
        
        with open(f'{output_dir}/simple_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        
        print("分析完成！")
        print(f"结果保存在: {output_dir}")
        print(f"- 分析报告: {output_dir}/simple_analysis_report.txt")
        print(f"- 详细结果: {output_dir}/simple_results.json")
        print(f"- 可视化图表: {output_dir}/*.png")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Simple label analysis")
    parser.add_argument("--data", default="global_space.jsonl", help="Input JSONL file")
    parser.add_argument("--out", default="analysis_results", help="Output directory")
    args = parser.parse_args()

    analyzer = SimpleLabelAnalyzer(args.data)
    analyzer.run_analysis(args.out)


if __name__ == "__main__":
    main()
