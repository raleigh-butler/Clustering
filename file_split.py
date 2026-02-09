import pandas as pd
from collections import defaultdict

def split_clusters_file(input_file):
    """
    Split a clusters TSV file into three parts:
    1. All protein functions except the last two from each cluster
    2. The penultimate (second-to-last) protein function from each cluster
    3. The last protein function from each cluster
    """
    
    # Read the TSV file
    df = pd.read_csv(input_file, sep='\t')
    
    # Group data by cluster ID
    cluster_groups = df.groupby('CLUSTER_ID')
    
    # Initialize lists to store the split data
    file1_data = []  # All except last two
    file2_data = []  # Penultimate
    file3_data = []  # Last
    
    # Process each cluster
    for cluster_id, group in cluster_groups:
        cluster_rows = group.values.tolist()
        cluster_size = len(cluster_rows)
        
        # File 1: All except last two
        for i in range(cluster_size - 2):
            file1_data.append(cluster_rows[i])
        
        # File 2: Penultimate (second-to-last) - only if cluster has at least 2 items
        if cluster_size >= 2:
            file2_data.append(cluster_rows[cluster_size - 2])
        
        # File 3: Last
        if cluster_size >= 1:
            file3_data.append(cluster_rows[cluster_size - 1])
    
    # Convert back to DataFrames
    columns = df.columns
    df1 = pd.DataFrame(file1_data, columns=columns)
    df2 = pd.DataFrame(file2_data, columns=columns)
    df3 = pd.DataFrame(file3_data, columns=columns)
    
    # Save the three files
    df1.to_csv('clusters_file1_except_last_two.tsv', sep='\t', index=False)
    df2.to_csv('clusters_file2_penultimate.tsv', sep='\t', index=False)
    df3.to_csv('clusters_file3_last.tsv', sep='\t', index=False)
    
    # Print summary
    print(f"Original file: {len(df)} rows")
    print(f"File 1 (all except last two): {len(df1)} rows")
    print(f"File 2 (penultimate): {len(df2)} rows")
    print(f"File 3 (last): {len(df3)} rows")
    print(f"Total: {len(df1) + len(df2) + len(df3)} rows")
    
    return df1, df2, df3

# Run the function
if __name__ == "__main__":
    input_filename = 'clusters_reformatted.tsv'
    df1, df2, df3 = split_clusters_file(input_filename)
    print("Files created successfully!")