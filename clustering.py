import litellm
import os
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

def parse_protein_sets(filename):
    """
    Parse a TSV file containing protein functional clusters.
    
    Returns:
        list of dicts: Each dict contains set_number, size, and proteins list
    """
    sets = []
    current_set = None
    
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
                
            # Check for set header (starts with >)
            if line.startswith('>'):
                # Parse header: ">2	size=25"
                parts = line.split('\t')
                set_number = int(parts[0][1:])  # Remove '>' and convert to int
                size = int(parts[1].split('=')[1])  # Extract number after 'size='
                
                current_set = {
                    'set_number': set_number,
                    'size': size,
                    'proteins': []
                }
                continue
            
            # Check for set separator
            if line == '//':
                if current_set is not None:
                    sets.append(current_set)
                    current_set = None
                continue
            
            # Add protein to current set
            if current_set is not None:
                # Handle tab-separated format - protein name is in first column
                protein_name = line.split('\t')[0]
                current_set['proteins'].append(protein_name)
    
    # Don't forget the last set if file doesn't end with //
    if current_set is not None:
        sets.append(current_set)
    
    return sets

def send_set_to_claude(protein_set: Dict[str, Any], api_key: str = None) -> str:
    """
    Send a protein set to Claude for analysis.
    
    Args:
        protein_set: Dictionary containing set_number, size, and proteins list
        api_key: Optional API key (will use ANTHROPIC_API_KEY env var if not provided)
    
    Returns:
        Response from Claude
    """
    if api_key is None:
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("API key required. Set ANTHROPIC_API_KEY environment variable or pass api_key parameter.")
    
    # Format the protein set for Claude
    proteins_text = "\n".join(f"- {protein}" for protein in protein_set['proteins'])
    
    message = f"""Role: You are an expert in bioinformatics and in prokaryotic biochemistry with knowledge about biochemical pathways and subsystems. In particular, you are familiar with the terminology and methodology of the SEED/RAST "subsystem approach" to genome annotation used by the Fellowship for Interpretation of Genomes.

Context: We are examining genetic clustering and considering what various functional roles have in common. 

Query: How are the following set of functional roles related and what biochemical processes or biological subsystems might they be part of?

Protein functional cluster (Set {protein_set['set_number']}) with {protein_set['size']} proteins:

{proteins_text}
"""

    try:
        response = litellm.completion(
            model="claude-3-sonnet-20240229",
            messages=[{"role": "user", "content": message}],
            api_key=api_key
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error analyzing set {protein_set['set_number']}: {str(e)}"

def analyze_sets_with_claude_parallel(filename: str, api_key: str = None, max_sets: int = None, max_workers: int = 5) -> List[Dict[str, Any]]:
    """
    Analyze protein sets in parallel using ThreadPoolExecutor for faster processing.
    
    Args:
        filename: Path to the TSV file
        api_key: Optional API key for Claude
        max_sets: Maximum number of sets to process (None for all)
        max_workers: Maximum number of concurrent threads (default 5)
    
    Returns:
        List of sets with Claude's analysis added
    """
    sets = parse_protein_sets(filename)
    
    if max_sets:
        sets = sets[:max_sets]
        print(f"Processing first {len(sets)} protein sets (limited by max_sets={max_sets})")
    else:
        print(f"Found {len(sets)} protein sets. Sending to Claude for parallel analysis...")
    
    print(f"Using {max_workers} concurrent workers")
    print("=" * 60)
    
    start_time = time.time()
    
    def process_set(protein_set):
        claude_response = send_set_to_claude(protein_set, api_key)
        protein_set['claude_analysis'] = claude_response
        return protein_set
    
    completed_sets = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_set = {executor.submit(process_set, protein_set): protein_set for protein_set in sets}
        
        # Process completed tasks
        for i, future in enumerate(as_completed(future_to_set), 1):
            protein_set = future.result()
            completed_sets.append(protein_set)
            
            print(f"\nCompleted Set {protein_set['set_number']} ({i}/{len(sets)})...")
            
            # Display results
            print(f"Set {protein_set['set_number']} (size={protein_set['size']}):")
            print(f"Proteins: {', '.join(protein_set['proteins'][:5])}")
            if len(protein_set['proteins']) > 5:
                print(f"... and {len(protein_set['proteins']) - 5} more")
            
            print(f"\nClaude's Analysis:")
            print("-" * 40)
            print(protein_set['claude_analysis'])
            print("=" * 60)
    
    elapsed_time = time.time() - start_time
    print(f"\nTotal processing time: {elapsed_time:.2f} seconds")
    print(f"Average time per set: {elapsed_time/len(sets):.2f} seconds")
    
    # Sort by original set number for consistency
    completed_sets.sort(key=lambda x: x['set_number'])
    return completed_sets

def analyze_sets_with_claude(filename: str, api_key: str = None, max_sets: int = None) -> List[Dict[str, Any]]:
    """
    Analyze protein sets and send each one to Claude for additional insights.
    (Original sequential version - kept for compatibility)
    
    Args:
        filename: Path to the TSV file
        api_key: Optional API key for Claude
        max_sets: Maximum number of sets to process (None for all)
    
    Returns:
        List of sets with Claude's analysis added
    """
    sets = parse_protein_sets(filename)
    
    if max_sets:
        sets = sets[:max_sets]
        print(f"Processing first {len(sets)} protein sets (limited by max_sets={max_sets})")
    else:
        print(f"Found {len(sets)} protein sets. Sending each to Claude for analysis...")
    
    print("=" * 60)
    
    for i, protein_set in enumerate(sets, 1):
        print(f"\nProcessing Set {protein_set['set_number']} ({i}/{len(sets)})...")
        
        # Send to Claude
        claude_response = send_set_to_claude(protein_set, api_key)
        protein_set['claude_analysis'] = claude_response
        
        # Display results
        print(f"\nSet {protein_set['set_number']} (size={protein_set['size']}):")
        print(f"Proteins: {', '.join(protein_set['proteins'][:5])}")
        if len(protein_set['proteins']) > 5:
            print(f"... and {len(protein_set['proteins']) - 5} more")
        
        print(f"\nClaude's Analysis:")
        print("-" * 40)
        print(claude_response)
        print("=" * 60)
    
    return sets

def analyze_sets(filename):
    """Analyze the protein sets and print summary information."""
    
    sets = parse_protein_sets(filename)
    
    print(f"Total number of sets: {len(sets)}")
    print(f"Set numbers range: {min(s['set_number'] for s in sets)} to {max(s['set_number'] for s in sets)}")
    print(f"Set sizes range: {min(s['size'] for s in sets)} to {max(s['size'] for s in sets)}")
    print()
    
    # Verify sizes match
    size_mismatches = []
    for protein_set in sets:
        if protein_set['size'] != len(protein_set['proteins']):
            size_mismatches.append(protein_set['set_number'])
    
    if size_mismatches:
        print(f"WARNING: Size mismatches in sets: {size_mismatches}")
    else:
        print("✓ All declared sizes match actual protein counts")
    print()
    
    # Show first few sets as examples
    print("First 3 sets:")
    for i, protein_set in enumerate(sets[:3]):
        print(f"\nSet {protein_set['set_number']} (size={protein_set['size']}):")
        print(f"  Actual protein count: {len(protein_set['proteins'])}")
        print("  First 3 proteins:")
        for protein in protein_set['proteins'][:3]:
            print(f"    - {protein}")
        if len(protein_set['proteins']) > 3:
            print(f"    ... and {len(protein_set['proteins']) - 3} more")
    
    return sets

# Example usage
if __name__ == "__main__":
    # Update this path to your file location
    filename = "/Users/raleigh/Desktop/FIG/Clustering/coreseed_role-clusters.top100.tsv"
    
    # Choose analysis mode - set to True to automatically use Claude
    use_claude = True  # Change to False if you don't want Claude analysis
    
    if use_claude:
        # API key - consider using environment variable for security
        api_key = "your-api-key-here"
        
        # Choose processing method - parallel is much faster
        use_parallel = True  # Set to False for sequential processing
        
        if use_parallel:
            protein_sets = analyze_sets_with_claude_parallel(filename, api_key, max_workers=5)  # Parallel processing
        else:
            protein_sets = analyze_sets_with_claude(filename, api_key)  # Sequential processing
        
        # Optional: Save results to file
        save_results = True  # Change to False if you don't want to save results
        if save_results:
            import csv
            output_file = filename.replace('.tsv', '_claude_analysis.tsv')
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f, delimiter='\t')
                # Write header
                writer.writerow(['set_number', 'size', 'proteins', 'claude_analysis'])
                # Write data
                for protein_set in protein_sets:
                    proteins_str = '\n'.join(protein_set['proteins'])
                    writer.writerow([
                        protein_set['set_number'],
                        protein_set['size'],
                        proteins_str,
                        protein_set['claude_analysis']
                    ])
            print(f"Results saved to: {output_file}")
    else:
        # Original analysis without Claude
        protein_sets = analyze_sets(filename)
    
    # Optional: Access individual sets
    # print(f"\nSet 2 contains {len(protein_sets[0]['proteins'])} proteins")
    # print("Proteins in Set 2:", protein_sets[0]['proteins'][:5])  # First 5 proteins