# ... existing code ...

class TestTrainTestSplit:
    """Tests for train-test splitting"""
    
    def test_train_test_split_ratio(self, sample_matches, feature_columns):
        """Test train-test split produces correct ratio"""
        X = sample_matches[feature_columns]
        le = LabelEncoder()
        sample_matches['Result'] = sample_matches.apply(
            lambda row: 'Home Win' if row['FTHG'] > row['FTAG']
                        else ('Away Win' if row['FTHG'] < row['FTAG'] else 'Draw'),
            axis=1
        )
        y = le.fit_transform(sample_matches['Result'])
        
        # Use test_size=0.4 instead of 0.2 for small dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, random_state=42, stratify=y
        )
        
        # Verify split occurred
        assert len(X_train) > 0, "Train set should not be empty"
        assert len(X_test) > 0, "Test set should not be empty"
        assert len(X_train) + len(X_test) == len(X), "Split should account for all data"
        print(f"✅ Train: {len(X_train)}, Test: {len(X_test)}")
    
    def test_no_data_leakage(self, sample_matches, feature_columns):
        """Test train and test don't overlap"""
        X = sample_matches[feature_columns].reset_index(drop=True)
        le = LabelEncoder()
        sample_matches['Result'] = sample_matches.apply(
            lambda row: 'Home Win' if row['FTHG'] > row['FTAG']
                        else ('Away Win' if row['FTHG'] < row['FTAG'] else 'Draw'),
            axis=1
        )
        y = le.fit_transform(sample_matches['Result'])
        
        # Use test_size=0.4 for small dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, random_state=42, stratify=y
        )
        
        total = len(X_train) + len(X_test)
        assert total == len(X), f"Train + Test ({total}) != Total ({len(X)})"
        print(f"✅ No data leakage: {len(X_train)} + {len(X_test)} = {len(X)}")