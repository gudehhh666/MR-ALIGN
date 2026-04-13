#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Individual Label Analysis - Decompose label combinations into individual labels
Analyze the reasonableness of individual thinking step labels
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Set
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from collections import Counter, defaultdict
import os
import warnings
warnings.filterwarnings('ignore')

# Set font
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class IndividualLabelAnalyzer:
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
        
        # Define the 15 individual thinking step types
        self.individual_labels = {
            "framing", "retrieval", "self_verification", "summarization", 
            "evaluation", "synthesis", "comparison", "explanation", 
            "backtracking", "case_analysis", "chaining", "decomposition", 
            "causal_reasoning", "categorization", "planning"
        }
        
        # Semantic descriptions for each individual label
        self.label_descriptions = {
            "framing": "Problem framing and understanding, clarifying scope and objectives",
            "retrieval": "Retrieving relevant information and knowledge, recalling known facts",
            "self_verification": "Self-verification and checking, confirming information accuracy",
            "summarization": "Summarizing and synthesizing information, forming conclusions",
            "evaluation": "Evaluation and judgment, weighing different options",
            "synthesis": "Comprehensive analysis, integrating multiple information sources",
            "comparison": "Comparative analysis, contrasting different options or situations",
            "explanation": "Explanation and clarification, describing reasons or mechanisms",
            "backtracking": "Backtracking thinking, reconsidering previous thoughts",
            "case_analysis": "Case analysis, specific situation analysis",
            "chaining": "Chain reasoning, logical connection and derivation",
            "decomposition": "Problem decomposition, breaking down complex problems",
            "causal_reasoning": "Causal reasoning, analyzing cause-effect relationships",
            "categorization": "Classification and organization, categorizing information",
            "planning": "Planning and strategizing, organizing approach to problems"
        }
        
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
    
    def decompose_labels(self) -> Tuple[List[str], List[str], List[int], List[int]]:
        """
        Decompose label combinations into individual labels
        Returns: (segments, individual_labels, segment_indices, original_step_indices)
        """
        all_segments = []
        individual_labels = []
        segment_indices = []
        original_step_indices = []
        
        for item_idx, item in enumerate(self.data):
            segments = item['segments']
            steps = item['steps']
            
            min_len = min(len(segments), len(steps))
            for step_idx in range(min_len):
                segment = segments[step_idx]
                step_labels = steps[step_idx]
                
                # Decompose each step into individual labels
                for label in step_labels:
                    if label in self.individual_labels:
                        all_segments.append(segment)
                        individual_labels.append(label)
                        segment_indices.append(item_idx)
                        original_step_indices.append(step_idx)
        
        return all_segments, individual_labels, segment_indices, original_step_indices
    
    def analyze_individual_label_quality(self) -> Dict[str, Any]:
        """Analyze quality of individual labels"""
        print("Analyzing individual label quality...")
        
        all_segments, individual_labels, segment_indices, step_indices = self.decompose_labels()
        
        # Calculate TF-IDF features
        print("Computing TF-IDF features...")
        tfidf_matrix = self.vectorizer.fit_transform(all_segments)
        
        # Analyze internal consistency of each individual label
        label_stats = {}
        
        for label in self.individual_labels:
            # Find segments with this label
            label_indices = [i for i, l in enumerate(individual_labels) if l == label]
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
                
                # Get sample texts
                sample_texts = [all_segments[i][:150] + '...' if len(all_segments[i]) > 150 
                               else all_segments[i] for i in label_indices[:5]]
                
                label_stats[label] = {
                    'count': len(label_indices),
                    'avg_internal_similarity': avg_similarity,
                    'std_similarity': std_similarity,
                    'sample_texts': sample_texts,
                    'description': self.label_descriptions.get(label, "")
                }
        
        return {
            'tfidf_matrix': tfidf_matrix,
            'all_segments': all_segments,
            'individual_labels': individual_labels,
            'segment_indices': segment_indices,
            'step_indices': step_indices,
            'label_stats': label_stats
        }
    
    def analyze_label_co_occurrence(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze co-occurrence patterns between individual labels"""
        print("Analyzing label co-occurrence patterns...")
        
        # Build co-occurrence matrix
        co_occurrence = defaultdict(lambda: defaultdict(int))
        label_counts = defaultdict(int)
        
        for item in self.data:
            steps = item['steps']
            for step_labels in steps:
                # Count individual label occurrences
                for label in step_labels:
                    if label in self.individual_labels:
                        label_counts[label] += 1
                
                # Count co-occurrences
                unique_labels = list(set(step_labels) & self.individual_labels)
                for i, label1 in enumerate(unique_labels):
                    for label2 in unique_labels[i+1:]:
                        co_occurrence[label1][label2] += 1
                        co_occurrence[label2][label1] += 1
        
        # Calculate co-occurrence strength (normalized by individual frequencies)
        co_occurrence_strength = {}
        for label1 in self.individual_labels:
            co_occurrence_strength[label1] = {}
            for label2 in self.individual_labels:
                if label1 != label2:
                    co_count = co_occurrence[label1][label2]
                    expected = (label_counts[label1] * label_counts[label2]) / sum(label_counts.values())
                    if expected > 0:
                        strength = co_count / expected
                    else:
                        strength = 0
                    co_occurrence_strength[label1][label2] = {
                        'count': co_count,
                        'strength': strength,
                        'frequency': co_count / max(label_counts[label1], 1)
                    }
        
        return {
            'co_occurrence': dict(co_occurrence),
            'co_occurrence_strength': co_occurrence_strength,
            'label_counts': dict(label_counts)
        }
    
    def find_misaligned_labels(self, analysis_data: Dict[str, Any], 
                              threshold: float = 0.25) -> List[Dict[str, Any]]:
        """Find potentially misaligned individual labels"""
        print("Finding potentially misaligned labels...")
        
        tfidf_matrix = analysis_data['tfidf_matrix']
        all_segments = analysis_data['all_segments']
        individual_labels = analysis_data['individual_labels']
        label_stats = analysis_data['label_stats']
        
        # Calculate label centroids
        label_centroids = {}
        for label in self.individual_labels:
            if label in label_stats:
                label_indices = [i for i, l in enumerate(individual_labels) if l == label]
                if len(label_indices) > 0:
                    label_centroids[label] = tfidf_matrix[label_indices].mean(axis=0).A1
        
        misaligned_segments = []
        
        for i, (segment, current_label) in enumerate(zip(all_segments, individual_labels)):
            if current_label not in label_centroids:
                continue
                
            current_embedding = tfidf_matrix[i].toarray()[0]
            current_similarity = cosine_similarity([current_embedding], 
                                                 [label_centroids[current_label]])[0][0]
            
            # Find best matching label
            best_label = None
            best_similarity = -1
            
            for label, centroid in label_centroids.items():
                sim = cosine_similarity([current_embedding], [centroid])[0][0]
                if sim > best_similarity:
                    best_similarity = sim
                    best_label = label
            
            # Check if there's significant misalignment
            if (best_label != current_label and 
                best_similarity - current_similarity > threshold):
                
                misaligned_segments.append({
                    'segment_index': i,
                    'segment_text': segment[:200] + '...' if len(segment) > 200 else segment,
                    'current_label': current_label,
                    'suggested_label': best_label,
                    'current_similarity': current_similarity,
                    'suggested_similarity': best_similarity,
                    'confidence': best_similarity - current_similarity
                })
        
        # Sort by confidence
        misaligned_segments.sort(key=lambda x: x['confidence'], reverse=True)
        return misaligned_segments
    
    def generate_individual_visualizations(self, analysis_data: Dict[str, Any], 
                                         co_occurrence_data: Dict[str, Any],
                                         output_dir: str) -> None:
        """Generate visualization charts for individual label analysis"""
        print("Generating individual label visualization charts...")
        
        label_stats = analysis_data['label_stats']
        
        # 1. Individual label consistency analysis
        if label_stats:
            labels = list(label_stats.keys())
            similarities = [stats['avg_internal_similarity'] for stats in label_stats.values()]
            counts = [stats['count'] for stats in label_stats.values()]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            
            # Consistency bar chart
            colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
            bars = ax1.bar(range(len(labels)), similarities, color=colors, alpha=0.8)
            ax1.set_xlabel('Individual Labels')
            ax1.set_ylabel('Average Internal Similarity')
            ax1.set_title('Individual Label Internal Consistency Analysis')
            ax1.set_xticks(range(len(labels)))
            ax1.set_xticklabels(labels, rotation=45, ha='right')
            ax1.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='Low Consistency Threshold')
            ax1.legend()
            
            # Add value labels on bars
            for bar, sim in zip(bars, similarities):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{sim:.3f}', ha='center', va='bottom', fontsize=8)
            
            # Frequency distribution
            bars2 = ax2.bar(range(len(labels)), counts, color=colors, alpha=0.8)
            ax2.set_xlabel('Individual Labels')
            ax2.set_ylabel('Occurrence Count')
            ax2.set_title('Individual Label Usage Frequency')
            ax2.set_xticks(range(len(labels)))
            ax2.set_xticklabels(labels, rotation=45, ha='right')
            
            # Add value labels on bars
            for bar, count in zip(bars2, counts):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts) * 0.01,
                        str(count), ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/individual_label_consistency.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 2. Co-occurrence heatmap
        co_occurrence_strength = co_occurrence_data['co_occurrence_strength']
        labels_list = sorted(list(self.individual_labels))
        
        # Create co-occurrence strength matrix
        strength_matrix = np.zeros((len(labels_list), len(labels_list)))
        for i, label1 in enumerate(labels_list):
            for j, label2 in enumerate(labels_list):
                if label1 in co_occurrence_strength and label2 in co_occurrence_strength[label1]:
                    strength_matrix[i][j] = co_occurrence_strength[label1][label2]['strength']
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(strength_matrix, dtype=bool))  # Show only lower triangle
        sns.heatmap(strength_matrix, 
                   mask=mask,
                   xticklabels=labels_list,
                   yticklabels=labels_list,
                   annot=True, 
                   fmt='.2f', 
                   cmap='RdYlBu_r',
                   center=1.0,
                   square=True)
        plt.title('Label Co-occurrence Strength Matrix\n(Values > 1 indicate higher than expected co-occurrence)')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/co_occurrence_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Label consistency vs frequency scatter plot
        if label_stats:
            plt.figure(figsize=(10, 6))
            
            for i, (label, stats) in enumerate(label_stats.items()):
                plt.scatter(stats['count'], stats['avg_internal_similarity'], 
                          s=100, alpha=0.7, label=label)
                plt.annotate(label, 
                           (stats['count'], stats['avg_internal_similarity']),
                           xytext=(5, 5), textcoords='offset points', fontsize=9)
            
            plt.xlabel('Label Occurrence Count')
            plt.ylabel('Average Internal Similarity')
            plt.title('Individual Label Consistency vs Frequency')
            plt.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='Low Consistency Threshold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{output_dir}/individual_consistency_scatter.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_individual_report(self, analysis_data: Dict[str, Any],
                                  co_occurrence_data: Dict[str, Any],
                                  misaligned_segments: List[Dict[str, Any]],
                                  output_path: str) -> None:
        """Generate individual label analysis report"""
        print("Generating individual label analysis report...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("Individual Thinking Step Label Analysis Report\n")
            f.write("=" * 55 + "\n\n")
            
            # Basic statistics
            f.write("1. Basic Statistics\n")
            f.write("-" * 20 + "\n")
            f.write(f"Analyzed records: {len(self.data)}\n")
            f.write(f"Total individual label instances: {len(analysis_data['individual_labels'])}\n")
            f.write(f"Number of unique individual labels: {len(self.individual_labels)}\n\n")
            
            # Individual label frequency
            label_counts = co_occurrence_data['label_counts']
            f.write("Individual label frequency distribution:\n")
            sorted_labels = sorted(label_counts.items(), key=lambda x: x[1], reverse=True)
            for label, count in sorted_labels:
                percentage = (count / sum(label_counts.values())) * 100
                f.write(f"  {label}: {count} occurrences ({percentage:.1f}%)\n")
            f.write("\n")
            
            # Individual label consistency analysis
            f.write("2. Individual Label Consistency Analysis\n")
            f.write("-" * 20 + "\n")
            
            label_stats = analysis_data['label_stats']
            consistency_sorted = sorted(label_stats.items(), 
                                      key=lambda x: x[1]['avg_internal_similarity'], 
                                      reverse=True)
            
            f.write("Labels ranked by internal consistency:\n")
            for i, (label, stats) in enumerate(consistency_sorted):
                f.write(f"{i+1:2d}. {label:15s}: similarity={stats['avg_internal_similarity']:.3f}, "
                       f"count={stats['count']:4d}, std={stats['std_similarity']:.3f}\n")
                f.write(f"    Description: {stats['description']}\n")
            f.write("\n")
            
            # High and low consistency labels
            high_consistency = [item for item in consistency_sorted 
                              if item[1]['avg_internal_similarity'] > 0.4]
            low_consistency = [item for item in consistency_sorted 
                             if item[1]['avg_internal_similarity'] < 0.25]
            
            f.write(f"High consistency labels (similarity > 0.4): {len(high_consistency)} labels\n")
            for label, stats in high_consistency:
                f.write(f"  - {label}: {stats['avg_internal_similarity']:.3f}\n")
            f.write("\n")
            
            f.write(f"Low consistency labels (similarity < 0.25): {len(low_consistency)} labels\n")
            for label, stats in low_consistency:
                f.write(f"  - {label}: {stats['avg_internal_similarity']:.3f}\n")
                f.write(f"    Sample text: {stats['sample_texts'][0] if stats['sample_texts'] else 'N/A'}\n")
            f.write("\n")
            
            # Co-occurrence analysis
            f.write("3. Label Co-occurrence Analysis\n")
            f.write("-" * 20 + "\n")
            
            # Find strongest co-occurrence pairs
            co_occurrence_strength = co_occurrence_data['co_occurrence_strength']
            strong_pairs = []
            for label1 in co_occurrence_strength:
                for label2, data in co_occurrence_strength[label1].items():
                    if data['strength'] > 1.5 and data['count'] >= 10:  # Strong co-occurrence
                        strong_pairs.append((label1, label2, data))
            
            strong_pairs.sort(key=lambda x: x[2]['strength'], reverse=True)
            
            f.write("Strongest co-occurrence pairs (strength > 1.5):\n")
            for label1, label2, data in strong_pairs[:15]:
                f.write(f"  {label1} + {label2}: strength={data['strength']:.2f}, "
                       f"count={data['count']}, frequency={data['frequency']:.3f}\n")
            f.write("\n")
            
            # Misaligned segments analysis
            f.write("4. Potentially Misaligned Labels\n")
            f.write("-" * 20 + "\n")
            f.write(f"Found {len(misaligned_segments)} potentially misaligned label instances\n\n")
            
            f.write("Top 15 misalignment cases:\n")
            for i, item in enumerate(misaligned_segments[:15]):
                f.write(f"\n{i+1}. Confidence: {item['confidence']:.3f}\n")
                f.write(f"   Current label: {item['current_label']} (similarity: {item['current_similarity']:.3f})\n")
                f.write(f"   Suggested label: {item['suggested_label']} (similarity: {item['suggested_similarity']:.3f})\n")
                f.write(f"   Text: {item['segment_text']}\n")
            
            # Summary and recommendations
            f.write("\n5. Summary and Recommendations\n")
            f.write("-" * 20 + "\n")
            
            # Calculate overall quality metrics
            all_similarities = [stats['avg_internal_similarity'] for stats in label_stats.values()]
            overall_quality = np.mean(all_similarities)
            quality_std = np.std(all_similarities)
            
            f.write(f"Overall label quality score: {overall_quality:.3f} ± {quality_std:.3f}\n")
            
            if overall_quality > 0.35:
                f.write("Assessment: Individual label quality is good overall\n")
            elif overall_quality > 0.25:
                f.write("Assessment: Individual label quality is moderate, with room for improvement\n")
            else:
                f.write("Assessment: Individual label quality needs significant improvement\n")
            
            f.write("\nRecommendations:\n")
            f.write("1. Focus on improving consistency for low-performing labels\n")
            f.write("2. Review and refine labeling guidelines for problematic labels\n")
            f.write("3. Consider merging or redefining semantically similar labels\n")
            f.write("4. Establish quality control mechanisms for label annotation\n")
            f.write("5. Provide additional training for annotators on unclear label categories\n")
            
            if strong_pairs:
                f.write("6. Consider the strong co-occurrence patterns when designing annotation guidelines\n")
            
            if len(misaligned_segments) > len(analysis_data['individual_labels']) * 0.1:
                f.write("7. High misalignment rate detected - review annotation process\n")
    
    def run_individual_analysis(self, output_dir: str = './individual_analysis_results') -> None:
        """Run complete individual label analysis"""
        print("Starting individual label analysis...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load data
        self.load_data(max_samples=6000)
        
        if not self.data:
            print("Error: No valid data")
            return
        
        # Analyze individual label quality
        analysis_data = self.analyze_individual_label_quality()
        
        # Analyze co-occurrence patterns
        co_occurrence_data = self.analyze_label_co_occurrence(analysis_data)
        
        # Find misaligned labels
        misaligned_segments = self.find_misaligned_labels(analysis_data)
        
        # Generate visualizations
        self.generate_individual_visualizations(analysis_data, co_occurrence_data, output_dir)
        
        # Generate report
        self.generate_individual_report(
            analysis_data, co_occurrence_data, misaligned_segments,
            f'{output_dir}/individual_label_analysis_report.txt'
        )
        
        # Save detailed results
        results = {
            'label_stats': {k: {**v, 'sample_texts': v['sample_texts'][:2]} 
                           for k, v in analysis_data['label_stats'].items()},
            'co_occurrence_data': co_occurrence_data,
            'misaligned_segments': misaligned_segments[:30],
            'basic_stats': {
                'total_records': len(self.data),
                'total_label_instances': len(analysis_data['individual_labels']),
                'unique_labels': len(self.individual_labels)
            }
        }
        
        with open(f'{output_dir}/individual_analysis_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        
        print("Individual label analysis completed!")
        print(f"Results saved in: {output_dir}")
        print(f"- Analysis report: {output_dir}/individual_label_analysis_report.txt")
        print(f"- Detailed results: {output_dir}/individual_analysis_results.json")
        print(f"- Visualization charts: {output_dir}/*.png")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Individual label analysis")
    parser.add_argument("--data", default="global_space.jsonl", help="Input JSONL file")
    parser.add_argument("--out", default="individual_analysis_results", help="Output directory")
    args = parser.parse_args()

    analyzer = IndividualLabelAnalyzer(args.data)
    analyzer.run_individual_analysis(args.out)


if __name__ == "__main__":
    main()
