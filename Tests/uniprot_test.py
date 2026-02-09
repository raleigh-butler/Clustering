import pandas as pd
import numpy as np
import re
import requests
import time
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class SimpleProteinClassifier:
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
        self.functional_data = {}
        
    def clean_name(self, protein_function):
        """Clean protein name for search"""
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
                    
                    # Extract function
                    function = ''
                    if 'comments' in result:
                        for comment in result['comments']:
                            if comment.get('commentType') == 'FUNCTION':
                                function = comment.get('texts', [{}])[0].get('value', '')
                    
                    # Extract keywords
                    keywords = []
                    if 'keywords' in result:
                        keywords = [kw.get('name', '') for kw in result['keywords']]
                    
                    return {'function': function, 'keywords': keywords}
        except:
            pass
        return None
    
    def create_features(self, protein_function, functional_data=None):
        """Create feature vector"""
        features = []
        
        # Basic text features
        text = protein_function.lower()
        
        # Boolean features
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
        
        # EC number features
        ec_match = re.search(r'EC\s+([\d\.]+)', protein_function)
        if ec_match:
            ec_parts = ec_match.group(1).split('.')
            features.append(float(ec_parts[0]) if ec_parts[0].isdigit() else 0)
            features.append(1)  # has_ec
        else:
            features.extend([0, 0])
        
        # Functional data features
        if functional_data:
            func_text = functional_data.get('function', '') + ' ' + ' '.join(functional_data.get('keywords', []))
            features.extend([
                1 if 'enzyme' in func_text.lower() else 0,
                1 if 'transport' in func_text.lower() else 0,
                1 if 'binding' in func_text.lower() else 0,
                len(functional_data.get('keywords', []))
            ])
        else:
            features.extend([0, 0, 0, 0])
        
        return np.array(features)
    
    def load_and_enrich_data(self, existing_file, training_file, testing_file, ground_truth_file=None, max_searches=20):
        """Load data and get functional info"""
        print("Loading data...")
        
        # Load datasets
        self.existing_df = pd.read_csv(existing_file, sep='\t')
        self.training_df = pd.read_csv(training_file, sep='\t')
        self.testing_df = pd.read_csv(testing_file, sep='\t')
        
        if ground_truth_file:
            self.ground_truth = pd.read_csv(ground_truth_file, sep='\t')
        else:
            self.ground_truth = None
        
        print(f"Loaded {len(self.existing_df)} existing, {len(self.training_df)} training, {len(self.testing_df)} testing")
        
        # Search functional data for subset
        print(f"Searching functional data for {max_searches} proteins...")
        search_proteins = self.existing_df['PROTEIN_FUNCTION'].tolist()[:max_searches]
        
        for i, protein in enumerate(search_proteins):
            if i % 5 == 0:
                print(f"Progress: {i}/{len(search_proteins)}")
            
            clean_name = self.clean_name(protein)
            func_data = self.search_uniprot(clean_name)
            if func_data:
                self.functional_data[protein] = func_data
            
            time.sleep(0.5)  # Rate limiting
        
        success_rate = len(self.functional_data) / len(search_proteins) * 100
        print(f"Successfully found functional data for {len(self.functional_data)}/{len(search_proteins)} proteins ({success_rate:.1f}%)")
    
    def train_classifier(self):
        """Train the classifier"""
        print("Training classifier...")
        
        # Create features for existing clusters
        X_train = []
        y_train = []
        
        for _, row in self.existing_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            cluster_id = row['CLUSTER_ID']
            
            func_data = self.functional_data.get(protein_func)
            features = self.create_features(protein_func, func_data)
            
            X_train.append(features)
            y_train.append(cluster_id)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Train classifier
        self.classifier.fit(X_train, y_train)
        
        # Calculate training accuracy
        train_acc = self.classifier.score(X_train, y_train)
        print(f"Training accuracy: {train_acc:.3f}")
    
    def make_predictions(self):
        """Make predictions for training and testing sets"""
        print("Making predictions...")
        
        # Training predictions
        X_train_new = []
        for _, row in self.training_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            func_data = self.functional_data.get(protein_func)
            features = self.create_features(protein_func, func_data)
            X_train_new.append(features)
        
        X_train_new = np.array(X_train_new)
        self.training_predictions = self.classifier.predict(X_train_new)
        self.training_probabilities = self.classifier.predict_proba(X_train_new)
        
        # Testing predictions
        X_test_new = []
        for _, row in self.testing_df.iterrows():
            protein_func = row['PROTEIN_FUNCTION']
            func_data = self.functional_data.get(protein_func)
            features = self.create_features(protein_func, func_data)
            X_test_new.append(features)
        
        X_test_new = np.array(X_test_new)
        self.testing_predictions = self.classifier.predict(X_test_new)
        self.testing_probabilities = self.classifier.predict_proba(X_test_new)
        
        print(f"Made predictions for {len(self.training_predictions)} training and {len(self.testing_predictions)} testing samples")
    
    def evaluate_accuracy(self):
        """Evaluate prediction accuracy"""
        if self.ground_truth is None:
            print("No ground truth available")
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
    
    def analyze_results(self):
        """Show prediction analysis"""
        print(f"\nPrediction Analysis:")
        
        # Training confidence stats
        train_conf = np.max(self.training_probabilities, axis=1)
        print(f"Training confidence - Mean: {train_conf.mean():.3f}, Range: {train_conf.min():.3f}-{train_conf.max():.3f}")
        
        # Testing confidence stats
        test_conf = np.max(self.testing_probabilities, axis=1)
        print(f"Testing confidence - Mean: {test_conf.mean():.3f}, Range: {test_conf.min():.3f}-{test_conf.max():.3f}")
        
        # Prediction distributions
        train_dist = Counter(self.training_predictions)
        test_dist = Counter(self.testing_predictions)
        print(f"Training predictions spread across {len(train_dist)} clusters")
        print(f"Testing predictions spread across {len(test_dist)} clusters")
        
        # Show top predictions
        print(f"\nTop 3 training predictions:")
        top_indices = np.argsort(train_conf)[-3:]
        for idx in reversed(top_indices):
            protein = self.training_df.iloc[idx]['PROTEIN_FUNCTION'][:60]
            cluster = self.training_predictions[idx]
            conf = train_conf[idx]
            print(f"  Cluster {cluster}: {protein}... (conf: {conf:.3f})")

def main():
    """Run simplified protein clustering"""
    print("="*60)
    print("SIMPLIFIED PROTEIN CLUSTERING")
    print("="*60)
    
    classifier = SimpleProteinClassifier()
    
    data_dir = '/Users/raleigh/Desktop/FIG/Clustering'
    
    # Load data and get functional info
    classifier.load_and_enrich_data(
        f'{data_dir}/clusters_minus_last.tsv',
        f'{data_dir}/clusters_last_training.tsv',
        f'{data_dir}/clusters_last_testing.tsv',
        f'{data_dir}/clusters_reformatted.tsv',
        max_searches=25  # Limit searches for speed
    )
    
    # Train and predict
    classifier.train_classifier()
    classifier.make_predictions()
    
    # Evaluate
    training_accuracy, testing_accuracy = classifier.evaluate_accuracy()
    classifier.analyze_results()
    
    print(f"\n" + "="*40)
    print("FINAL RESULTS")
    print("="*40)
    print(f"Training Accuracy: {training_accuracy:.1%}")
    print(f"Testing Accuracy: {testing_accuracy:.1%}")
    print(f"Functional data success: {len(classifier.functional_data)} proteins")

if __name__ == "__main__":
    main()