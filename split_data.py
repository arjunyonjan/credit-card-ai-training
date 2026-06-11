import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('credit_card_default.csv')
X = df.drop('default payment next month', axis=1)
y = df['default payment next month']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Save splits
X_train.to_csv('X_train.csv', index=False)
X_val.to_csv('X_val.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_val.to_csv('y_val.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"Default rates - Train: {y_train.mean()*100:.1f}%, Val: {y_val.mean()*100:.1f}%, Test: {y_test.mean()*100:.1f}%")
