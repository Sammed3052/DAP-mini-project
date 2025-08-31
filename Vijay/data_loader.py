import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_process_data(input_file="data/historical_sports_data.csv", output_file="data/processed_sports_data.csv"):
    # Load dataset
    df = pd.read_csv(input_file)
    
    # Initialize LabelEncoders
    team_encoder = LabelEncoder()
    venue_encoder = LabelEncoder()
    result_encoder = LabelEncoder()
    
    # Encode categorical features
    df["team1"] = team_encoder.fit_transform(df["team1"])
    df["team2"] = team_encoder.transform(df["team2"])
    df["venue"] = venue_encoder.fit_transform(df["venue"])
    df["result"] = result_encoder.fit_transform(df["result"])
    
    # Save the processed dataset
    df.to_csv(output_file, index=False)
    
    return df, team_encoder, venue_encoder, result_encoder

if __name__ == "__main__":
    df, team_encoder, venue_encoder, result_encoder = load_and_process_data()
    print("Data processing complete. Processed file saved as data/processed_sports_data.csv")
