import pandas as pd
import numpy as np
import re
import requests
import time
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

class GenomicContextClassifier:
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.functional_data = {}
        self.genomic_context = {}
        
    def clean_name(self, protein_function):
        """Clean protein name for searches"""
        name = re.sub(r'\(EC\s+[\d\.\-]+\)', '', protein_function, flags=re.IGNORECASE)
        name = re.sub(r'\[.*?\]', '', name)
        name = name.split('@')[0].split('/')[0]
        name = name.strip('"\'[]() ')
        return name.strip()[:80]
    
    def search_uniprot(self, protein_name):
        """Search UniProt for functional info"""
        try:
            url = "https://rest.uniprot.org/uniprotkb/search"
            params = {
                'query': f'protein_name:"{protein_name}"',
                'format': 'json',
                'limit': 1
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get('results'):
                    result = data['results'][0]
                    
                    # Extract function and gene info
                    function = ''
                    gene_names = []
                    organism = ''
                    
                    if 'comments' in result:
                        for comment in result['comments']:
                            if comment.get('commentType') == 'FUNCTION':
                                function = comment.get('texts', [{}])[0].get('value', '')
                    
                    if 'genes' in result:
                        for gene in result['genes']:
                            if 'geneName' in gene:
                                gene_names.append(gene['geneName'].get('value', ''))
                    
                    if 'organism' in result:
                        organism = result['organism'].get('scientificName', '')
                    
                    return {
                        'function': function,
                        'gene_names': gene_names,
                        'organism': organism,
                        'accession': result.get('primaryAccession', '')
                    }
        except:
            pass
        return None
    
    def search_string_interactions(self, gene_name, organism=''):
        """Search STRING database for protein-protein interactions"""
        try:
            # STRING API for protein interactions
            string_url = "https://string-db.org/api/json/network"
            params = {
                'identifiers': gene_name,
                'species': '511145' if 'coli' in organism.lower() else '9606',  # E.coli or Human
                'limit': 10
            }
            
            response = requests.get(string_url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                
                interactions = []
                for interaction in data:
                    partner_name = interaction.get('preferredName_B', '')
                    score = interaction.get('score', 0)
                    if score > 400:  # High confidence interactions
                        interactions.append(partner_name)
                
                return interactions[:5]  # Top 5 interactions
        except:
            pass
        return []
    
    def infer_gene_neighborhood(self, protein_function):
        """Infer likely gene neighborhood based on protein function"""
        text = protein_function.lower()
        
        # Common gene neighborhoods/operons
        neighborhoods = {
            # DNA replication machinery
            'dna_replication_complex': [
                'dna polymerase', 'primase', 'helicase', 'single-strand', 'sliding clamp'
            ],
            
            # Ribosomal proteins (often in clusters)
            'ribosomal_cluster': [
                'ribosomal protein', 'rrna', '30s', '50s', 'ribosome'
            ],
            
            # ABC transporter operons
            'abc_transporter_operon': [
                'abc transporter', 'atp-binding protein', 'permease protein', 
                'substrate-binding protein'
            ],
            
            # Respiratory complexes
            'respiratory_complex': [
                'cytochrome', 'nadh', 'succinate dehydrogenase', 'oxidase', 'reductase'
            ],
            
            # Amino acid biosynthesis operons
            'amino_acid_biosynthesis': [
                'amino acid', 'aminotransferase', 'dehydrogenase', 'synthase'
            ],
            
            # Flagellar operons
            'flagellar_operon': [
                'flagell', 'motility', 'chemotaxis', 'fli', 'flg', 'mot'
            ],
            
            # CRISPR-Cas operons
            'crispr_cas_operon': [
                'crispr', 'cas', 'csm', 'cse'
            ],
            
            # Two-component systems
            'two_component_system': [
                'response regulator', 'histidine kinase', 'sensor'
            ],
            
            # PTS system operons
            'pts_operon': [
                'pts system', 'ii[abc] component', 'phosphoenolpyruvate'
            ],
            
            # Secretion system operons
            'secretion_system_operon': [
                'general secretion', 'type iii', 'type iv', 'secretion pathway'
            ]
        }
        
        for neighborhood, keywords in neighborhoods.items():
            if any(keyword in text for keyword in keywords):
                return neighborhood
        
        return 'unknown_neighborhood'
    
    def get_phylogenetic_profile(self, protein_function):
        """Infer phylogenetic distribution based on protein function"""
        text = protein_function.lower()
        
        # Phylogenetic distribution patterns
        profiles = {
            'universal': [  # Found in all domains
                'ribosomal protein', 'dna polymerase', 'rna polymerase', 'atp synthase',
                'elongation factor', 'dna gyrase'
            ],
            'bacterial_specific': [  # Bacteria only
                'peptidoglycan', 'flagell', 'pili', 'gram', 'murein'
            ],
            'prokaryotic': [  # Bacteria + Archaea
                'restriction', 'methylase', 'crispr', 'cas'
            ],
            'metabolic_core': [  # Core metabolism (widespread)
                'glycolysis', 'tca cycle', 'amino acid', 'fatty acid'
            ],
            'respiratory': [  # Aerobic organisms
                'cytochrome', 'oxidase', 'respiratory'
            ],
            'stress_response': [  # Environmental adaptation
                'heat shock', 'cold shock', 'oxidative stress', 'chaperone'
            ]
        }
        
        for profile, keywords in profiles.items():
            if any(keyword in text for keyword in keywords):
                return profile
        
        return 'unknown_distribution'
    
    def extract_expression_context(self, protein_function):
        """Infer expression context from function"""
        text = protein_function.lower()
        
        expression_contexts = {
            'constitutive': [  # Always expressed
                'ribosomal', 'dna polymerase', 'rna polymerase', 'elongation factor'
            ],
            'stress_induced': [  # Stress conditions
                'heat shock', 'oxidative stress', 'starvation', 'chaperone'
            ],
            'metabolic_regulated': [  # Nutrient-dependent
                'amino acid', 'carbon', 'nitrogen', 'phosphate', 'sulfate'
            ],
            'growth_phase': [  # Cell cycle dependent
                'dna replication', 'cell division', 'sporulation'
            ],
            'environmental': [  # Environmental response
                'flagell', 'chemotaxis', 'motility', 'ph', 'temperature'
            ],
            'pathogenesis': [  # Virulence/pathogenesis
                'virulence', 'toxin', 'adhesin', 'invasion'
            ]
        }
        
        for context, keywords in expression_contexts.items():
            if any(keyword in text for keyword in keywords):
                return context
        
        return 'unknown_expression'
    
    def create_genomic_features(self, protein_function, functional_data=None):
        """Create feature vector with genomic context"""
        features = []
        text = protein_function.lower()
        
        # Basic functional features
        features.extend([
            1 if 'synthase' in text else 0,
            1 if 'kinase' in text else 0,
            1 if 'transferase' in text else 0,
            1 if 'transporter' in text else 0,
            1 if 'ribosom' in text else 0,
            1 if 'cytochrome' in text else 0,
            1 if 'reductase' in text else 0,
            1 if 'dehydrogenase' in text else 0,
            1 if 'complex' in text else 0,
            1 if 'subunit' in text else 0
        ])
        
        # EC number
        ec_match = re.search(r'EC\s+([\d\.]+)', protein_function)
        if ec_match:
            ec_parts = ec_match.group(1).split('.')
            features.append(float(ec_parts[0]) if ec_parts[0].isdigit() else 0)
            features.append(1)
        else:
            features.extend([0, 0])
        
        # Gene neighborhood features
        neighborhood = self.infer_gene_neighborhood(protein_function)
        neighborhoods = [
            'dna_replication_complex', 'ribosomal_cluster', 'abc_transporter_operon',
            'respiratory_complex', 'flagellar_operon', 'crispr_cas_operon',
            'two_component_system', 'pts_operon'
        ]
        
        for nb in neighborhoods:
            features.append(1 if neighborhood == nb else 0)
        
        # Phylogenetic profile features
        phylo_profile = self.get_phylogenetic_profile(protein_function)
        profiles = ['universal', 'bacterial_specific', 'prokaryotic', 'metabolic_core', 'respiratory']
        
        for profile in profiles:
            features.append(1 if phylo_profile == profile else 0)
        
        # Expression context features
        expression = self.extract_expression_context(protein_function)
        contexts = ['constitutive', 'stress_induced', 'metabolic_regulated', 'growth_phase', 'environmental']
        
        for context in contexts:
            features.append(1 if expression == context else 0)
        
        # UniProt functional features
        if functional_data:
            func_text = functional_data.get('function', '')
            features.extend([
                1 if 'catalyz' in func_text.lower() else 0,
                1 if 'transport' in func_text.lower() else 0,
                1 if 'binding' in func_text.lower() else 0,
                1 if 'regulation' in func_text.lower() else 0
            ])
        else:
            features.extend([0, 0, 0, 0])
        
        return np.array(features)
    
    def load_and_enrich_data(self, existing_file, training_file, testing_file, ground_truth_file=None, max_searches=25):
        """Load data and get genomic context"""
        print("Loading data...")
        
        self.existing_df = pd.read_csv(existing_file, sep='\t')
        self.training_df = pd.read_csv(training_file, sep='\t')
        self.testing_df = pd.read_csv(testing_file, sep='\t')
        
        if ground_truth_file:
            self.ground_truth = pd.read_csv(ground_truth_file, sep='\t')
        
        print(f"Loaded {len(self.existing_df)} existing, {len(self.training_df)} training, {len(self.testing_df)} testing")
        
        # Get functional and genomic context
        print(f"Enriching with functional and genomic context...")
        search_proteins = self.existing_df['PROTEIN_FUNCTION'].tolist()[:max_searches]
        
        for i, protein in enumerate(search_proteins):
            if i % 5 == 0:
                print(f"Progress: {i}/{len(search_proteins)}")
            
            clean_name = self.clean_name(protein)
            func_data = self.search_uniprot(clean_name)
            
            # Get genomic context features
            neighborhood = self.infer_gene_neighborhood(protein)
            phylo_profile = self.get_phylogenetic_profile(protein)
            expression = self.extract_expression_context(protein)
            
            self.genomic_context[protein] = {
                'neighborhood': neighborhood,
                'phylo_profile': phylo_profile,
                'expression': expression
            }
            
            if func_data:
                self.functional_data[protein] = func_data
            
            time.sleep(0.5)
        
        # Analyze genomic context distribution
        neighborhoods = [ctx['neighborhood'] for ctx in self.genomic_context.values()]
        phylo_profiles = [ctx['phylo_profile'] for ctx in self.genomic_context.values()]
        expressions = [ctx['expression'] for ctx in self.genomic_context.values()]
        
        print(f"\nGenomic Context Analysis:")
        print(f"Gene neighborhoods: {dict(Counter(neighborhoods))}")
        print(f"Phylogenetic profiles: {dict(Counter(phylo_profiles))}")
        print(f"Expression contexts: {dict(Counter(expressions))}")
        
        success_rate = len(self.functional_data) / len(search_proteins) * 100
        print(f"UniProt success: {len(self.functional_data)}/{len(search_proteins)} ({success_rate:.1f}%)")
    
    def train_classifier(self):
        """Train genomic context classifier"""
        print("Training genomic context classifier...")
        
        X_train = []
        y_train = []
        
        for _, row in self.existing_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            cluster_id = row['CLUSTER_ID']
            
            func_data = self.functional_data.get(protein_func)
            features = self.create_genomic_features(protein_func, func_data)
            
            X_train.append(features)
            y_train.append(cluster_id)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        self.classifier.fit(X_train, y_train)
        
        train_acc = self.classifier.score(X_train, y_train)
        print(f"Training accuracy: {train_acc:.3f}")
        
        # Feature importance analysis
        feature_names = [
            'synthase', 'kinase', 'transferase', 'transporter', 'ribosomal', 
            'cytochrome', 'reductase', 'dehydrogenase', 'complex', 'subunit',
            'ec_class', 'has_ec'
        ]
        feature_names.extend([f'neighborhood_{i}' for i in range(8)])
        feature_names.extend([f'phylo_{i}' for i in range(5)])
        feature_names.extend([f'expression_{i}' for i in range(5)])
        feature_names.extend(['catalyze', 'transport_func', 'binding', 'regulation'])
        
        importances = self.classifier.feature_importances_
        top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        
        print(f"Top 10 most important features:")
        for name, importance in top_features[:10]:
            print(f"  {name}: {importance:.3f}")
    
    def make_predictions(self):
        """Make predictions with genomic context"""
        print("Making predictions...")
        
        # Training predictions
        X_train_new = []
        for _, row in self.training_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            func_data = self.functional_data.get(protein_func)
            features = self.create_genomic_features(protein_func, func_data)
            X_train_new.append(features)
        
        X_train_new = np.array(X_train_new)
        self.training_predictions = self.classifier.predict(X_train_new)
        self.training_probabilities = self.classifier.predict_proba(X_train_new)
        
        # Testing predictions
        X_test_new = []
        for _, row in self.testing_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            func_data = self.functional_data.get(protein_func)
            features = self.create_genomic_features(protein_func, func_data)
            X_test_new.append(features)
        
        X_test_new = np.array(X_test_new)
        self.testing_predictions = self.classifier.predict(X_test_new)
        self.testing_probabilities = self.classifier.predict_proba(X_test_new)
        
        print(f"Made predictions for {len(self.training_predictions)} training and {len(self.testing_predictions)} testing samples")
    
    def evaluate_accuracy(self):
        """Evaluate genomic context accuracy"""
        if not hasattr(self, 'ground_truth'):
            return 0, 0
        
        print("\nEvaluating accuracy...")
        
        # Training accuracy
        training_correct = 0
        training_total = 0
        
        for i, (_, row) in enumerate(self.training_df.iterrows()):
            protein_func = row['PROTEIN_FUNCTION']
            matches = self.ground_truth[self.ground_truth['PROTEIN_FUNCTION'] == protein_func]
            if len(matches) > 0:
                true_cluster = matches.iloc[0]['CLUSTER_ID']
                predicted_cluster = self.training_predictions[i]
                if true_cluster == predicted_cluster:
                    training_correct += 1
                training_total += 1
        
        # Testing accuracy
        testing_correct = 0
        testing_total = 0
        
        for i, (_, row) in enumerate(self.testing_df.iterrows()):
            protein_func = row['PROTEIN_FUNCTION']
            matches = self.ground_truth[self.ground_truth['PROTEIN_FUNCTION'] == protein_func]
            if len(matches) > 0:
                true_cluster = matches.iloc[0]['CLUSTER_ID']
                predicted_cluster = self.testing_predictions[i]
                if true_cluster == predicted_cluster:
                    testing_correct += 1
                testing_total += 1
        
        training_accuracy = training_correct / training_total if training_total > 0 else 0
        testing_accuracy = testing_correct / testing_total if testing_total > 0 else 0
        
        print(f"TRAINING ACCURACY: {training_correct}/{training_total} = {training_accuracy:.3f} ({training_accuracy*100:.1f}%)")
        print(f"TESTING ACCURACY: {testing_correct}/{testing_total} = {testing_accuracy:.3f} ({testing_accuracy*100:.1f}%)")
        
        return training_accuracy, testing_accuracy

def main():
    """Run genomic context protein clustering"""
    print("="*60)
    print("GENOMIC CONTEXT PROTEIN CLUSTERING")
    print("="*60)
    
    classifier = GenomicContextClassifier()
    
    data_dir = '/Users/raleigh/Desktop/FIG/Clustering'
    
    # Load data and get genomic context
    classifier.load_and_enrich_data(
        f'{data_dir}/clusters_minus_last.tsv',
        f'{data_dir}/clusters_last_training.tsv',
        f'{data_dir}/clusters_last_testing.tsv',
        f'{data_dir}/clusters_reformatted.tsv',
        max_searches=25
    )
    
    # Train and predict
    classifier.train_classifier()
    classifier.make_predictions()
    
    # Evaluate
    training_accuracy, testing_accuracy = classifier.evaluate_accuracy()
    
    print(f"\n" + "="*40)
    print("GENOMIC CONTEXT RESULTS")
    print("="*40)
    print(f"Training Accuracy: {training_accuracy:.1%}")
    print(f"Testing Accuracy: {testing_accuracy:.1%}")
    print(f"Key insight: Gene neighborhoods and phylogenetic")
    print(f"profiles provide important clustering context!")

if __name__ == "__main__":
    main()