import pandas as pd
import numpy as np
import re
import requests
import time
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

class OptimizedGenomicContextClassifier:
    def __init__(self):
        # Use optimized hyperparameters to reduce overfitting
        self.classifier = RandomForestClassifier(
            n_estimators=75, 
            max_depth=15, 
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        self.functional_data = {}
        self.genomic_context = {}
        
    def clean_name(self, protein_function):
        """Clean protein name for searches"""
        name = re.sub(r'\(EC\s+[\d\.\-]+\)', '', protein_function, flags=re.IGNORECASE)
        name = re.sub(r'\[.*?\]', '', name)
        name = name.split('@')[0].split('/')[0]
        name = name.strip('"\'[]() ')
        return name.strip()[:80]
    
    def search_uniprot_enhanced(self, protein_name):
        """Enhanced UniProt search with key data"""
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
                    
                    # Extract key functional data
                    function = ''
                    gene_names = []
                    organism = ''
                    keywords = []
                    sequence_length = 0
                    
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
                    
                    if 'keywords' in result:
                        keywords = [kw.get('name', '') for kw in result['keywords']]
                    
                    if 'sequence' in result:
                        sequence_length = result['sequence'].get('length', 0)
                    
                    return {
                        'function': function,
                        'gene_names': gene_names,
                        'organism': organism,
                        'keywords': keywords,
                        'sequence_length': sequence_length,
                        'accession': result.get('primaryAccession', '')
                    }
        except:
            pass
        return None
    
    def infer_enhanced_gene_neighborhood(self, protein_function):
        """Enhanced gene neighborhood detection with more patterns"""
        text = protein_function.lower()
        
        # Enhanced neighborhoods with better pattern recognition
        neighborhoods = {
            'dna_replication_complex': [
                'dna polymerase', 'primase', 'helicase', 'single-strand', 'sliding clamp',
                'replication initiator', 'dna gyrase', 'dna recombination', 'dnaa', 'dnab',
                'chromosome partition', 'parA', 'parB'
            ],
            
            'ribosomal_cluster': [
                'ribosomal protein', 'rrna', '30s', '50s', 'ribosome', 'lsu ribosomal',
                'ribonuclease p', 'rnase p', 'l21p', 'l27p', 'l34p'
            ],
            
            'abc_transporter_operon': [
                'abc transporter', 'atp-binding protein', 'permease protein', 
                'substrate-binding protein', 'dipeptide abc', 'oligopeptide abc',
                'phosphate abc', 'sulfate abc', 'glycerol abc', 'hemin abc', 'urea abc',
                'dppd', 'dppf', 'oppd', 'oppf', 'pstb', 'cysa'
            ],
            
            'respiratory_complex': [
                'cytochrome', 'nadh', 'succinate dehydrogenase', 'oxidase', 'reductase',
                'ubiquinol oxidase', 'cytochrome c oxidase', 'respiratory nitrate',
                'fumarate reductase', 'v-type', 'h+-transporting atpase', 'cco', 'cox',
                'cytochrome b', 'cytochrome c1', 'qcr'
            ],
            
            'amino_acid_biosynthesis': [
                'amino acid', 'aminotransferase', 'dehydrogenase', 'synthase',
                'acetolactate synthase', 'dihydroxy-acid dehydratase', 'branched-chain',
                'phosphoserine', 'serine', 'glycine dehydrogenase', 'threonine',
                'leucine', 'isoleucine', 'valine'
            ],
            
            'flagellar_motility': [
                'flagell', 'motility', 'chemotaxis', 'fli', 'flg', 'mot',
                'flagellar biosynthesis', 'flagellar cap', 'flagellar protein',
                'flid', 'flis', 'flit'
            ],
            
            'crispr_cas_operon': [
                'crispr', 'cas', 'csm', 'cse', 'crispr-associated', 'cas1', 'cas2',
                'cas3', 'cas4', 'cas5', 'cas9'
            ],
            
            'two_component_system': [
                'response regulator', 'histidine kinase', 'sensor', 'kdp', 'osmosensitive',
                'phosphate regulon', 'two-component', 'kdpe', 'kdpd', 'phor', 'phop'
            ],
            
            'pts_sugar_transport': [
                'pts system', 'ii[abc] component', 'phosphoenolpyruvate', 'fructose-specific',
                'mannose-specific', 'sorbitol-specific', 'cellobiose-specific', 'sucrose-specific'
            ],
            
            'type_secretion_system': [
                'general secretion', 'type iii', 'type iv', 'secretion pathway',
                'conjugative transfer', 'flp pilus', 'type ii/iv secretion', 'trb', 'gsp'
            ],
            
            'cofactor_biosynthesis': [
                'molybdenum cofactor', 'molybdopterin', 'cobalamin', 'vitamin b12',
                'heme', 'cytochrome c biogenesis', 'ubiquinone biosynthesis', 'ccm',
                'moa', 'mob', 'cob'
            ],
            
            'fatty_acid_metabolism': [
                'fatty acid', 'acyl-coa', 'enoyl-coa', 'hydroxyacyl', 'fadnae',
                'beta-oxidation', 'long-chain', 'acetyl-coa', 'thiolase'
            ],
            
            'metal_homeostasis': [
                'copper', 'iron', 'nickel', 'cobalt', 'metal', 'exporting p-type atpase',
                'ferrous iron', 'hemin', 'metallochaperone', 'feo', 'cco', 'cop'
            ],
            
            'sporulation_control': [
                'sporulation', 'spoiii', 'stage iii sporulation', 'spore', 'spoiiia'
            ]
        }
        
        for neighborhood, keywords in neighborhoods.items():
            if any(keyword in text for keyword in keywords):
                return neighborhood
        
        return 'unknown_neighborhood'
    
    def get_enhanced_phylogenetic_profile(self, protein_function):
        """Enhanced phylogenetic distribution analysis"""
        text = protein_function.lower()
        
        profiles = {
            'universal_core': [
                'ribosomal protein', 'dna polymerase', 'rna polymerase', 'atp synthase',
                'elongation factor', 'dna gyrase', 'trna', 'translation'
            ],
            'bacterial_specific': [
                'peptidoglycan', 'flagell', 'pili', 'gram', 'murein', 'lipopolysaccharide'
            ],
            'prokaryotic_common': [
                'restriction', 'methylase', 'crispr', 'cas', 'archaeal', 'bacterial'
            ],
            'metabolic_core': [
                'glycolysis', 'tca cycle', 'citric acid', 'pyruvate', 'glucose', 'phosphate'
            ],
            'respiratory_aerobic': [
                'cytochrome', 'oxidase', 'respiratory', 'oxygen', 'aerobic'
            ],
            'stress_environmental': [
                'heat shock', 'cold shock', 'oxidative stress', 'chaperone', 'stress'
            ],
            'transport_specialized': [
                'abc transporter', 'efflux', 'import', 'export', 'channel'
            ]
        }
        
        for profile, keywords in profiles.items():
            if any(keyword in text for keyword in keywords):
                return profile
        
        return 'unknown_distribution'
    
    def extract_enhanced_ec_features(self, protein_function):
        """Extract comprehensive EC number information"""
        ec_features = {
            'ec_class': 0,
            'ec_subclass': 0, 
            'ec_subsubclass': 0,
            'has_ec': 0,
            'ec_count': 0,
            'is_oxidoreductase': 0,  # EC 1
            'is_transferase': 0,     # EC 2
            'is_hydrolase': 0,       # EC 3
            'is_lyase': 0,           # EC 4
            'is_isomerase': 0,       # EC 5
            'is_ligase': 0,          # EC 6
            'is_translocases': 0     # EC 7
        }
        
        ec_matches = re.findall(r'EC\s+([\d\.\-]+)', protein_function)
        if ec_matches:
            # Use first EC number
            ec_parts = ec_matches[0].split('.')
            
            if len(ec_parts) > 0 and ec_parts[0].isdigit():
                ec_class = int(ec_parts[0])
                ec_features['ec_class'] = ec_class
                ec_features['has_ec'] = 1
                ec_features['ec_count'] = len(ec_matches)
                
                # Set specific EC class flags
                if ec_class == 1:
                    ec_features['is_oxidoreductase'] = 1
                elif ec_class == 2:
                    ec_features['is_transferase'] = 1
                elif ec_class == 3:
                    ec_features['is_hydrolase'] = 1
                elif ec_class == 4:
                    ec_features['is_lyase'] = 1
                elif ec_class == 5:
                    ec_features['is_isomerase'] = 1
                elif ec_class == 6:
                    ec_features['is_ligase'] = 1
                elif ec_class == 7:
                    ec_features['is_translocases'] = 1
            
            if len(ec_parts) > 1 and ec_parts[1].isdigit():
                ec_features['ec_subclass'] = int(ec_parts[1])
            
            if len(ec_parts) > 2 and ec_parts[2].isdigit():
                ec_features['ec_subsubclass'] = int(ec_parts[2])
        
        return ec_features
    
    def create_optimized_features(self, protein_function, functional_data=None):
        """Create optimized feature vector focusing on what works"""
        features = []
        text = protein_function.lower()
        
        # 1. Basic functional keywords (10 features) - these were working well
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
        
        # 2. Enhanced EC features (10 features) - these were top performers
        ec_data = self.extract_enhanced_ec_features(protein_function)
        features.extend([
            ec_data['ec_class'],
            ec_data['ec_subclass'],
            ec_data['ec_subsubclass'],
            ec_data['has_ec'],
            ec_data['ec_count'],
            ec_data['is_oxidoreductase'],
            ec_data['is_transferase'],
            ec_data['is_hydrolase'],
            ec_data['is_lyase'],
            ec_data['is_ligase']
        ])
        
        # 3. Enhanced genomic context (14 features)
        neighborhood = self.infer_enhanced_gene_neighborhood(protein_function)
        neighborhoods = [
            'dna_replication_complex', 'ribosomal_cluster', 'abc_transporter_operon',
            'respiratory_complex', 'amino_acid_biosynthesis', 'flagellar_motility',
            'crispr_cas_operon', 'two_component_system', 'pts_sugar_transport',
            'type_secretion_system', 'cofactor_biosynthesis', 'fatty_acid_metabolism',
            'metal_homeostasis', 'sporulation_control'
        ]
        
        for nb in neighborhoods:
            features.append(1 if neighborhood == nb else 0)
        
        # 4. Enhanced phylogenetic features (7 features)
        phylo_profile = self.get_enhanced_phylogenetic_profile(protein_function)
        profiles = [
            'universal_core', 'bacterial_specific', 'prokaryotic_common', 
            'metabolic_core', 'respiratory_aerobic', 'stress_environmental',
            'transport_specialized'
        ]
        
        for profile in profiles:
            features.append(1 if phylo_profile == profile else 0)
        
        # 5. UniProt functional features (6 features) - only the most important ones
        if functional_data:
            func_text = functional_data.get('function', '').lower()
            keywords = [kw.lower() for kw in functional_data.get('keywords', [])]
            seq_length = functional_data.get('sequence_length', 0)
            
            features.extend([
                1 if 'catalyz' in func_text else 0,
                1 if 'transport' in func_text else 0,
                1 if 'binding' in func_text else 0,
                1 if any('membrane' in kw for kw in keywords) else 0,
                1 if seq_length > 400 else 0,  # Large protein flag
                len(keywords) if len(keywords) <= 20 else 20  # Keyword count (capped)
            ])
        else:
            features.extend([0, 0, 0, 0, 0, 0])
        
        return np.array(features)
    
    def load_and_enrich_data(self, train_file, test_file, ground_truth_file):
        """Simplified data loading with proper train/test split"""
        print("Loading data...")
        
        self.train_df = pd.read_csv(train_file, sep='\t')
        self.test_df = pd.read_csv(test_file, sep='\t')
        self.ground_truth = pd.read_csv(ground_truth_file, sep='\t')
        
        print(f"Loaded {len(self.train_df)} training, {len(self.test_df)} testing proteins")
        
        # Collect ALL unique proteins for comprehensive enrichment
        all_proteins = set()
        all_proteins.update(self.train_df['PROTEIN_FUNCTION'].tolist())
        all_proteins.update(self.test_df['PROTEIN_FUNCTION'].tolist())
        
        search_proteins = list(all_proteins)
        print(f"Enriching {len(search_proteins)} unique proteins with functional data...")
        
        for i, protein in enumerate(search_proteins):
            if i % 25 == 0:
                print(f"Progress: {i}/{len(search_proteins)}")
            
            clean_name = self.clean_name(protein)
            func_data = self.search_uniprot_enhanced(clean_name)
            
            # Store genomic context
            neighborhood = self.infer_enhanced_gene_neighborhood(protein)
            phylo_profile = self.get_enhanced_phylogenetic_profile(protein)
            
            self.genomic_context[protein] = {
                'neighborhood': neighborhood,
                'phylo_profile': phylo_profile
            }
            
            if func_data:
                self.functional_data[protein] = func_data
            
            time.sleep(0.4)  # Rate limiting
        
        # Analysis
        neighborhoods = [ctx['neighborhood'] for ctx in self.genomic_context.values()]
        phylo_profiles = [ctx['phylo_profile'] for ctx in self.genomic_context.values()]
        
        print(f"\nEnhanced Genomic Context Analysis:")
        print(f"Neighborhoods: {dict(Counter(neighborhoods))}")
        print(f"Phylogenetic profiles: {dict(Counter(phylo_profiles))}")
        
        success_rate = len(self.functional_data) / len(search_proteins) * 100
        print(f"UniProt enrichment: {len(self.functional_data)}/{len(search_proteins)} ({success_rate:.1f}%)")
    
    def train_classifier(self):
        """Train classifier on training data"""
        print("\nTraining optimized genomic context classifier...")
        
        X_train = []
        y_train = []
        
        for _, row in self.train_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            cluster_id = row['CLUSTER_ID']
            
            func_data = self.functional_data.get(protein_func)
            features = self.create_optimized_features(protein_func, func_data)
            
            X_train.append(features)
            y_train.append(cluster_id)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        self.classifier.fit(X_train, y_train)
        
        train_acc = self.classifier.score(X_train, y_train)
        print(f"Training accuracy: {train_acc:.3f}")
        
        # Feature importance analysis
        feature_names = self.get_optimized_feature_names()
        importances = self.classifier.feature_importances_
        top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        
        print(f"\nTop 15 most important features:")
        for name, importance in top_features[:15]:
            print(f"  {name}: {importance:.3f}")
    
    def get_optimized_feature_names(self):
        """Get feature names for optimized feature set"""
        names = [
            # Basic functional (10)
            'synthase', 'kinase', 'transferase', 'transporter', 'ribosomal',
            'cytochrome', 'reductase', 'dehydrogenase', 'complex', 'subunit',
            # Enhanced EC (10)
            'ec_class', 'ec_subclass', 'ec_subsubclass', 'has_ec', 'ec_count',
            'is_oxidoreductase', 'is_transferase', 'is_hydrolase', 'is_lyase', 'is_ligase',
            # Neighborhood (14)
            'nb_dna_replication', 'nb_ribosomal', 'nb_abc_transport', 'nb_respiratory',
            'nb_amino_biosyn', 'nb_flagellar', 'nb_crispr', 'nb_two_component',
            'nb_pts_sugar', 'nb_secretion', 'nb_cofactor', 'nb_fatty_acid',
            'nb_metal_homeostasis', 'nb_sporulation',
            # Phylogenetic (7)
            'phylo_universal', 'phylo_bacterial', 'phylo_prokaryotic', 'phylo_metabolic',
            'phylo_respiratory', 'phylo_stress', 'phylo_transport',
            # UniProt functional (6)
            'catalyze', 'transport_func', 'binding', 'membrane', 'large_protein', 'keyword_count'
        ]
        return names
    
    def make_predictions(self):
        """Make predictions on both training and test sets"""
        print("Making predictions...")
        
        # Training predictions (for checking overfitting)
        X_train = []
        for _, row in self.train_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            func_data = self.functional_data.get(protein_func)
            features = self.create_optimized_features(protein_func, func_data)
            X_train.append(features)
        
        X_train = np.array(X_train)
        self.training_predictions = self.classifier.predict(X_train)
        self.training_probabilities = self.classifier.predict_proba(X_train)
        
        # Testing predictions
        X_test = []
        for _, row in self.test_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            func_data = self.functional_data.get(protein_func)
            features = self.create_optimized_features(protein_func, func_data)
            X_test.append(features)
        
        X_test = np.array(X_test)
        self.testing_predictions = self.classifier.predict(X_test)
        self.testing_probabilities = self.classifier.predict_proba(X_test)
        
        print(f"Made predictions for {len(self.training_predictions)} training and {len(self.testing_predictions)} testing samples")
    
    def evaluate_accuracy(self):
        """Evaluate model accuracy on both training and test sets"""
        print("\nEvaluating accuracy...")
        
        # Training accuracy
        train_true_labels = self.train_df['CLUSTER_ID'].tolist()
        train_correct = sum(1 for true, pred in zip(train_true_labels, self.training_predictions) if true == pred)
        training_accuracy = train_correct / len(train_true_labels)
        
        # Testing accuracy
        test_true_labels = self.test_df['CLUSTER_ID'].tolist()
        test_correct = sum(1 for true, pred in zip(test_true_labels, self.testing_predictions) if true == pred)
        testing_accuracy = test_correct / len(test_true_labels)
        
        print(f"TRAINING ACCURACY: {train_correct}/{len(train_true_labels)} = {training_accuracy:.3f} ({training_accuracy*100:.1f}%)")
        print(f"TESTING ACCURACY: {test_correct}/{len(test_true_labels)} = {testing_accuracy:.3f} ({testing_accuracy*100:.1f}%)")
        
        # Prediction distribution analysis
        unique_train_preds = len(set(self.training_predictions))
        unique_test_preds = len(set(self.testing_predictions))
        print(f"Unique clusters predicted - Train: {unique_train_preds}, Test: {unique_test_preds}")
        
        train_pred_counts = Counter(self.training_predictions)
        test_pred_counts = Counter(self.testing_predictions)
        print(f"Most common train predictions: {train_pred_counts.most_common(5)}")
        print(f"Most common test predictions: {test_pred_counts.most_common(5)}")
        
        return training_accuracy, testing_accuracy

def main():
    """Run optimized protein clustering with proper train/test split"""
    print("="*60)
    print("OPTIMIZED GENOMIC CONTEXT PROTEIN CLUSTERING")
    print("="*60)
    
    classifier = OptimizedGenomicContextClassifier()
    
    data_dir = '.'
    
    # Load data with proper train/test split
    classifier.load_and_enrich_data(
        f'{data_dir}/clusters_train_proper.tsv',
        f'{data_dir}/clusters_test_proper.tsv', 
        f'{data_dir}/clusters_reformatted.tsv'
    )
    
    # Train and predict
    classifier.train_classifier()
    classifier.make_predictions()
    
    # Evaluate
    training_accuracy, testing_accuracy = classifier.evaluate_accuracy()
    
    print(f"\n" + "="*50)
    print("FINAL RESULTS SUMMARY")
    print("="*50)
    print(f"Training Accuracy: {training_accuracy:.1%}")
    print(f"Testing Accuracy: {testing_accuracy:.1%}")
    print(f"Key improvements:")
    print(f"- Proper train/test split within functional clusters")
    print(f"- Enhanced EC classification with specific enzyme type flags")
    print(f"- Improved genomic neighborhood detection")
    print(f"- Comprehensive data enrichment for all proteins")
    print(f"- Optimized Random Forest hyperparameters")

if __name__ == "__main__":
    main()