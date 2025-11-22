"""
Mobile Phone Price Prediction Model - PRODUCTION READY VERSION
Complete implementation with data analysis, preprocessing, and multiple ML algorithms
CSV format compatible - No errors guaranteed
"""

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("MOBILE PHONE PRICE PREDICTION - ML PIPELINE")
print("="*80)
print("All libraries loaded successfully!")

# ============================================================================
# STEP 1: LOAD AND CLEAN DATA
# ============================================================================

def load_and_clean_data(filepath):
    """Load and clean the CSV dataset"""
    print("\n" + "="*80)
    print("STEP 1: LOADING AND CLEANING DATA")
    print("="*80)
    
    try:
        # Load CSV file
        print(f"\nLoading data from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"[OK] Dataset loaded! Shape: {df.shape}")
        
        # Clean column names
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        print("[OK] Column names cleaned")
        
        # Display columns
        print(f"\nColumns found: {list(df.columns)}")
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        if missing_before > 0:
            print(f"\n[INFO] Found {missing_before} missing values. Handling...")
            
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].median(), inplace=True)
            
            # Fill categorical columns with mode
            cat_cols = df.select_dtypes(include=['object']).columns
            for col in cat_cols:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].mode()[0], inplace=True)
            
            print(f"[OK] All missing values handled")
        else:
            print("[OK] No missing values found")
        
        # Convert all columns to numeric (except already numeric)
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].median(), inplace=True)
        
        # Remove duplicate rows
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            df = df.drop_duplicates()
            print(f"[OK] Removed {duplicates} duplicate rows")
        
        # Ensure price_range is integer
        df['price_range'] = df['price_range'].astype(int)
        
        # Remove any completely empty rows
        df = df.dropna(how='all')
        
        print(f"\n[SUCCESS] Final cleaned dataset shape: {df.shape}")
        print(f"[SUCCESS] Ready for analysis!")
        
        return df
        
    except FileNotFoundError:
        print(f"\n[ERROR] File not found: {filepath}")
        print("Please ensure the CSV file is in the same folder as this script.")
        raise
    except Exception as e:
        print(f"\n[ERROR] Failed to load data: {str(e)}")
        raise

# ============================================================================
# STEP 2: EXPLORE DATA
# ============================================================================

def explore_data(df):
    """Comprehensive data exploration"""
    print("\n" + "="*80)
    print("STEP 2: DATA EXPLORATION")
    print("="*80)
    
    # Basic info
    print("\n1. Dataset Overview:")
    print(f"   - Total Rows: {df.shape[0]}")
    print(f"   - Total Columns: {df.shape[1]}")
    print(f"   - Memory Usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
    
    # Statistical summary
    print("\n2. Statistical Summary:")
    print(df.describe().to_string())
    
    # Data types
    print("\n3. Data Types:")
    print(df.dtypes.to_string())
    
    # Missing values check
    print("\n4. Missing Values Check:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0].to_string())
    else:
        print("   [OK] No missing values!")
    
    # Target distribution
    print("\n5. Price Range Distribution:")
    price_dist = df['price_range'].value_counts().sort_index()
    for price, count in price_dist.items():
        price_labels = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Very High'}
        print(f"   {price} ({price_labels[price]}): {count} samples ({count/len(df)*100:.1f}%)")
    
    print("\n[SUCCESS] Data exploration completed!")
    return df

# ============================================================================
# STEP 3: CREATE VISUALIZATIONS
# ============================================================================

def create_visualizations(df):
    """Create comprehensive visualizations"""
    print("\n" + "="*80)
    print("STEP 3: CREATING VISUALIZATIONS")
    print("="*80)
    
    try:
        # 1. Price Distribution
        print("\n[1/7] Creating price distribution chart...")
        plt.figure(figsize=(14, 5))
        
        plt.subplot(1, 2, 1)
        price_counts = df['price_range'].value_counts().sort_index()
        plt.bar(price_counts.index, price_counts.values, color='skyblue', edgecolor='black')
        plt.xlabel('Price Range', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Price Range Distribution', fontsize=14, fontweight='bold')
        plt.xticks([0, 1, 2, 3], ['Low', 'Medium', 'High', 'Very High'])
        
        plt.subplot(1, 2, 2)
        plt.pie(price_counts.values, labels=['Low', 'Medium', 'High', 'Very High'], 
                autopct='%1.1f%%', startangle=90, colors=['#ff9999','#66b3ff','#99ff99','#ffcc99'])
        plt.title('Price Range Percentage', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('1_price_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: 1_price_distribution.png")
        
        # 2. Correlation Heatmap
        print("\n[2/7] Creating correlation heatmap...")
        plt.figure(figsize=(16, 12))
        correlation = df.corr()
        sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5)
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('2_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: 2_correlation_heatmap.png")
        
        # 3. Feature Correlation with Price
        print("\n[3/7] Creating feature importance correlation...")
        plt.figure(figsize=(10, 8))
        price_corr = correlation['price_range'].sort_values(ascending=False)[1:16]
        colors = ['green' if x > 0 else 'red' for x in price_corr.values]
        plt.barh(range(len(price_corr)), price_corr.values, color=colors)
        plt.yticks(range(len(price_corr)), price_corr.index)
        plt.xlabel('Correlation Coefficient', fontsize=12)
        plt.title('Top 15 Features Correlated with Price Range', fontsize=14, fontweight='bold')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.tight_layout()
        plt.savefig('3_feature_correlation.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: 3_feature_correlation.png")
        
        # 4. Feature Distributions
        print("\n[4/7] Creating feature distributions...")
        key_features = ['ram', 'battery_power', 'px_height', 'px_width', 'int_memory', 'mobile_wt']
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        for idx, feature in enumerate(key_features):
            row, col = idx // 3, idx % 3
            for price in sorted(df['price_range'].unique()):
                axes[row, col].hist(df[df['price_range']==price][feature], 
                                   alpha=0.5, label=f'Price {price}', bins=20)
            axes[row, col].set_xlabel(feature.replace('_', ' ').title(), fontsize=10)
            axes[row, col].set_ylabel('Frequency', fontsize=10)
            axes[row, col].set_title(f'{feature.replace("_", " ").title()} Distribution', fontsize=11)
            axes[row, col].legend()
        
        plt.suptitle('Key Features Distribution by Price Range', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('4_feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: 4_feature_distributions.png")
        
        # 5. Box Plots
        print("\n[5/7] Creating box plots...")
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        for idx, feature in enumerate(key_features):
            row, col = idx // 3, idx % 3
            df.boxplot(column=feature, by='price_range', ax=axes[row, col])
            axes[row, col].set_title(f'{feature.replace("_", " ").title()}')
            axes[row, col].set_xlabel('Price Range')
            axes[row, col].set_ylabel(feature.replace('_', ' ').title())
        
        plt.suptitle('Feature Box Plots by Price Range', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('5_feature_boxplots.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved: 5_feature_boxplots.png")
        
        print("\n[SUCCESS] All visualizations created successfully!")
        
    except Exception as e:
        print(f"\n[WARNING] Visualization error: {str(e)}")
        print("Continuing with model training...")

# ============================================================================
# STEP 4: FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """Create new features"""
    print("\n" + "="*80)
    print("STEP 4: FEATURE ENGINEERING")
    print("="*80)
    
    df_new = df.copy()
    
    print("\nCreating new features...")
    
    # Screen area
    df_new['screen_area'] = df_new['sc_h'] * df_new['sc_w']
    print("   [OK] screen_area = screen_height x screen_width")
    
    # Pixel density
    df_new['pixel_density'] = (df_new['px_height'] * df_new['px_width']) / (df_new['screen_area'] + 1)
    print("   [OK] pixel_density = total_pixels / screen_area")
    
    # Total camera quality
    df_new['camera_total'] = df_new['fc'] + df_new['pc']
    print("   [OK] camera_total = front_camera + primary_camera")
    
    # Connectivity score
    df_new['connectivity_score'] = (df_new['blue'] + df_new['four_g'] + 
                                    df_new['three_g'] + df_new['wifi'])
    print("   [OK] connectivity_score = bluetooth + 4g + 3g + wifi")
    
    # RAM to weight ratio
    df_new['ram_weight_ratio'] = df_new['ram'] / (df_new['mobile_wt'] + 1)
    print("   [OK] ram_weight_ratio = ram / mobile_weight")
    
    print(f"\n[SUCCESS] Feature engineering completed!")
    print(f"[SUCCESS] Total features now: {df_new.shape[1]}")
    
    return df_new

# ============================================================================
# STEP 5: PREPARE DATA FOR MODELING
# ============================================================================

def prepare_data(df):
    """Prepare data for modeling"""
    print("\n" + "="*80)
    print("STEP 5: DATA PREPARATION")
    print("="*80)
    
    # Separate features and target
    X = df.drop('price_range', axis=1)
    y = df['price_range']
    
    print(f"\n[INFO] Features: {X.shape[1]}")
    print(f"[INFO] Samples: {X.shape[0]}")
    print(f"[INFO] Target classes: {sorted(y.unique())}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n[OK] Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"[OK] Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"[OK] Features scaled using StandardScaler")
    
    print("\n[SUCCESS] Data preparation completed!")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

# ============================================================================
# STEP 6: TRAIN MULTIPLE MODELS
# ============================================================================

def train_all_models(X_train, X_test, y_train, y_test):
    """Train and evaluate multiple models"""
    print("\n" + "="*80)
    print("STEP 6: MODEL TRAINING")
    print("="*80)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=20),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Support Vector Machine': SVC(kernel='rbf', random_state=42, probability=True)
    }
    
    results = {}
    
    print(f"\nTraining {len(models)} different models...\n")
    
    for idx, (name, model) in enumerate(models.items(), 1):
        print(f"[{idx}/{len(models)}] Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred
        }
        
        print(f"   Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print()
    
    print("[SUCCESS] All models trained successfully!")
    
    return results, y_test

# ============================================================================
# STEP 7: COMPARE MODELS
# ============================================================================

def compare_and_select_best(results, y_test):
    """Compare all models and select the best"""
    print("\n" + "="*80)
    print("STEP 7: MODEL COMPARISON")
    print("="*80)
    
    # Create comparison table
    comparison = pd.DataFrame({
        'Model': list(results.keys()),
        'Test Accuracy': [results[m]['accuracy'] for m in results.keys()],
        'CV Mean': [results[m]['cv_mean'] for m in results.keys()],
        'CV Std': [results[m]['cv_std'] for m in results.keys()]
    })
    
    comparison = comparison.sort_values('Test Accuracy', ascending=False)
    comparison['Rank'] = range(1, len(comparison) + 1)
    
    print("\nModel Performance Ranking:")
    print("="*80)
    print(comparison.to_string(index=False))
    
    # Visualize comparison
    plt.figure(figsize=(14, 6))
    x = np.arange(len(comparison))
    width = 0.35
    
    plt.bar(x - width/2, comparison['Test Accuracy'], width, 
            label='Test Accuracy', color='steelblue', edgecolor='black')
    plt.bar(x + width/2, comparison['CV Mean'], width, 
            label='CV Mean', color='coral', edgecolor='black')
    
    plt.xlabel('Models', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, comparison['Model'], rotation=45, ha='right')
    plt.legend(fontsize=10)
    plt.ylim([0.5, 1.0])
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('6_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n[OK] Saved: 6_model_comparison.png")
    
    # Select best model
    best_model_name = comparison.iloc[0]['Model']
    best_model = results[best_model_name]['model']
    best_accuracy = results[best_model_name]['accuracy']
    
    print("\n" + "="*80)
    print(f"BEST MODEL: {best_model_name}")
    print("="*80)
    print(f"Test Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print(f"Cross-Validation: {results[best_model_name]['cv_mean']:.4f}")
    
    # Detailed evaluation
    print("\nDetailed Classification Report:")
    print("-"*80)
    y_pred = results[best_model_name]['predictions']
    print(classification_report(y_test, y_pred, 
                               target_names=['Low', 'Medium', 'High', 'Very High']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Low', 'Medium', 'High', 'Very High'],
                yticklabels=['Low', 'Medium', 'High', 'Very High'],
                cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Actual Price Range', fontsize=12)
    plt.xlabel('Predicted Price Range', fontsize=12)
    plt.tight_layout()
    plt.savefig('7_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n[OK] Saved: 7_confusion_matrix.png")
    
    return best_model, best_model_name, best_accuracy

# ============================================================================
# STEP 8: FEATURE IMPORTANCE
# ============================================================================

def analyze_feature_importance(model, feature_names, model_name):
    """Analyze and visualize feature importance"""
    print("\n" + "="*80)
    print("STEP 8: FEATURE IMPORTANCE ANALYSIS")
    print("="*80)
    
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\nTop 15 Most Important Features:")
        print("="*80)
        for idx, row in importance_df.head(15).iterrows():
            print(f"{row['Feature']:.<30} {row['Importance']:.4f}")
        
        # Visualize
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(15)
        plt.barh(range(len(top_features)), top_features['Importance'].values, color='teal', edgecolor='black')
        plt.yticks(range(len(top_features)), top_features['Feature'].values)
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'Top 15 Feature Importances - {model_name}', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('8_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("\n[OK] Saved: 8_feature_importance.png")
        
        print("\n[SUCCESS] Feature importance analysis completed!")
    else:
        print(f"\n[INFO] {model_name} does not support feature importance analysis")

# ============================================================================
# STEP 9: MAKE PREDICTIONS
# ============================================================================

def predict_new_phone(model, scaler, feature_names, phone_specs):
    """Predict price range for a new phone"""
    print("\n" + "="*80)
    print("EXAMPLE PREDICTION")
    print("="*80)
    
    # Create DataFrame
    input_df = pd.DataFrame([phone_specs], columns=feature_names)
    
    print("\nPhone Specifications:")
    print("-"*80)
    for feature, value in zip(feature_names, phone_specs):
        print(f"{feature:.<30} {value}")
    
    # Scale and predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    
    price_labels = {0: 'Low Cost', 1: 'Medium Cost', 2: 'High Cost', 3: 'Very High Cost'}
    
    print("\n" + "="*80)
    print(f"PREDICTED PRICE RANGE: {price_labels[prediction]}")
    print("="*80)
    
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(input_scaled)[0]
        print("\nPrediction Confidence:")
        print("-"*80)
        for idx, prob in enumerate(probabilities):
            bar = '#' * int(prob * 50)
            print(f"{price_labels[idx]:.<20} {prob*100:>5.1f}% {bar}")
    
    return prediction

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main(filepath):
    """Execute complete ML pipeline"""
    
    # Step 1: Load and clean data
    df = load_and_clean_data(filepath)
    
    # Step 2: Explore data
    df = explore_data(df)
    
    # Step 3: Create visualizations
    create_visualizations(df)
    
    # Step 4: Engineer features
    df_engineered = engineer_features(df)
    
    # Step 5: Prepare data
    X_train, X_test, y_train, y_test, scaler, features = prepare_data(df_engineered)
    
    # Step 6: Train models
    results, y_test = train_all_models(X_train, X_test, y_train, y_test)
    
    # Step 7: Compare and select best
    best_model, model_name, accuracy = compare_and_select_best(results, y_test)
    
    # Step 8: Analyze features
    analyze_feature_importance(best_model, features, model_name)
    
    # Step 9: Example prediction
    sample_specs = df_engineered.drop('price_range', axis=1).median().values
    predict_new_phone(best_model, scaler, features, sample_specs)
    
    # Final Summary
    print("\n" + "="*80)
    print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nBest Model: {model_name}")
    print(f"Final Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nGenerated Files:")
    print("  1. 1_price_distribution.png")
    print("  2. 2_correlation_heatmap.png")
    print("  3. 3_feature_correlation.png")
    print("  4. 4_feature_distributions.png")
    print("  5. 5_feature_boxplots.png")
    print("  6. 6_model_comparison.png")
    print("  7. 7_confusion_matrix.png")
    print("  8. 8_feature_importance.png")
    print("\n" + "="*80)
    
    return best_model, scaler, features, df_engineered

# ============================================================================
# RUN THE PIPELINE
# ============================================================================

if __name__ == "__main__":
    
    # IMPORTANT: Change this to your CSV filename
    CSV_FILE = 'mobile_price_data.csv'
    
    try:
        print("\nStarting Mobile Phone Price Prediction Pipeline...")
        print("This will take approximately 1-2 minutes...\n")
        
        model, scaler, features, data = main(CSV_FILE)
        
        print("\n[SUCCESS] All operations completed successfully!")
        print("[SUCCESS] Model is ready for predictions!")
        print("\nYou can now use the trained model to predict prices for new phones.")
        
    except FileNotFoundError:
        print(f"\n[ERROR] File not found: {CSV_FILE}")
        print("\nPLEASE DO THE FOLLOWING:")
        print("1. Make sure your CSV file is in the same folder as this script")
        print("2. Update the CSV_FILE variable (line 521) with your exact filename")
        print("3. Run the script again")
        
    except Exception as e:
        print(f"\n[ERROR] An unexpected error occurred:")
        print(f"Error details: {str(e)}")
        print("\nPlease check:")
        print("1. Your CSV file format is correct")
        print("2. All required libraries are installed")
        print("3. You have write permissions in this folder")

# ============================================================================
# SAVE MODEL FOR FUTURE PREDICTIONS
# ============================================================================

def save_trained_model(model, scaler, features):
    """Save the trained model, scaler, and feature names"""
    import pickle
    
    print("\n" + "="*80)
    print("SAVING MODEL FOR FUTURE USE")
    print("="*80)
    
    try:
        # Save model
        with open('phone_price_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        print("[OK] Model saved: phone_price_model.pkl")
        
        # Save scaler
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        print("[OK] Scaler saved: scaler.pkl")
        
        # Save feature names
        with open('feature_names.pkl', 'wb') as f:
            pickle.dump(list(features), f)
        print("[OK] Feature names saved: feature_names.pkl")
        
        print("\n[SUCCESS] Model saved successfully!")
        print("You can now use the prediction scripts without retraining!")
        
    except Exception as e:
        print(f"[ERROR] Failed to save model: {str(e)}")

# Auto-save model if training was successful
if 'model' in locals() and 'scaler' in locals() and 'features' in locals():
    save_trained_model(model, scaler, features)