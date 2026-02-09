#!/usr/bin/env python3
"""
Create proper train/test split from clusters_reformatted.tsv
Maintains 75-85% training, 15-25% testing split within each cluster
"""

import pandas as pd
import random

def create_train_test_split():
    # Set random seed for reproducibility
    random.seed(42)
    
    # Read the ground truth data
    df = pd.read_csv('clusters_reformatted.tsv', sep='\t')
    print(f"Loaded {len(df)} total proteins from {df['CLUSTER_ID'].nunique()} clusters")
    
    # Group by cluster and get sizes
    cluster_sizes = df.groupby('CLUSTER_ID').size()
    valid_clusters = cluster_sizes[cluster_sizes >= 4]
    
    print(f"Clusters with 4+ proteins: {len(valid_clusters)}")
    print(f"Size distribution: {valid_clusters.value_counts().sort_index()}")
    
    train_data = []
    test_data = []
    
    # Process each valid cluster
    for cluster_id in sorted(valid_clusters.index):
        cluster_proteins = df[df['CLUSTER_ID'] == cluster_id].copy()
        size = len(cluster_proteins)
        
        # Calculate split (aim for ~20% test)
        test_count = max(1, round(size * 0.2))
        train_count = size - test_count
        train_percent = (train_count / size) * 100
        
        # Shuffle proteins within cluster
        cluster_proteins = cluster_proteins.sample(frac=1, random_state=42 + cluster_id)
        
        # Split
        test_proteins = cluster_proteins.head(test_count)
        train_proteins = cluster_proteins.tail(train_count)
        
        train_data.append(train_proteins)
        test_data.append(test_proteins)
        
        print(f"Cluster {cluster_id} (size {size}): {train_count} train, {test_count} test ({train_percent:.1f}% train)")
    
    # Combine all data
    train_df = pd.concat(train_data, ignore_index=True)
    test_df = pd.concat(test_data, ignore_index=True)
    
    # Save files
    train_df.to_csv('clusters_train_proper.tsv', sep='\t', index=False)
    test_df.to_csv('clusters_test_proper.tsv', sep='\t', index=False)
    
    # Summary
    total_train = len(train_df)
    total_test = len(test_df)
    overall_train_percent = (total_train / (total_train + total_test)) * 100
    
    print(f"\n=== FINAL SPLIT SUMMARY ===")
    print(f"Training: {total_train} proteins ({overall_train_percent:.1f}%)")
    print(f"Testing: {total_test} proteins ({100 - overall_train_percent:.1f}%)")
    print(f"Total: {total_train + total_test} proteins")
    print(f"Training clusters: {train_df['CLUSTER_ID'].nunique()}")
    print(f"Testing clusters: {test_df['CLUSTER_ID'].nunique()}")
    
    # Verify no protein overlap
    train_proteins = set(train_df['PROTEIN_FUNCTION'])
    test_proteins = set(test_df['PROTEIN_FUNCTION'])
    overlap = train_proteins.intersection(test_proteins)
    print(f"Protein overlap: {len(overlap)} (should be 0)")
    
    print(f"\nFiles created:")
    print(f"- clusters_train_proper.tsv ({total_train} proteins)")
    print(f"- clusters_test_proper.tsv ({total_test} proteins)")
    
    return train_df, test_df

if __name__ == "__main__":
    train_df, test_df = create_train_test_split()