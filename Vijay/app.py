from flask import Flask, render_template, redirect, url_for, request, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
import bcrypt
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import joblib
import os

# Ensure non-GUI backend for Matplotlib (for server compatibility)
import matplotlib
matplotlib.use('Agg')

# Ensure data directory exists
os.makedirs('data', exist_ok=True)

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize database
db = SQLAlchemy(app)

# Initialize login manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)  # Store as string

# Load user for Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.query.get_or_404(int(user_id))

# Team and venue mapping dictionaries
TEAMS = {
    1: "Mumbai Indians",
    2: "Chennai Super Kings",
    3: "Lucknow Super Giants",
    4: "Royal Challengers Bangalore",
    5: "Sunrisers Hyderabad",
    6: "Gujarat Titans",
    7: "Kolkata Knight Riders",
    8: "Delhi Capitals",
    9: "Punjab Kings",
    10: "Rajasthan Royals"
}

VENUES = {
    1: "M. A. Chidambaram Stadium",
    2: "Wankhede Stadium",
    3: "Eden Gardens",
    4: "M. Chinnaswamy Stadium",
    5: "Arun Jaitley Stadium",
    6: "Rajiv Gandhi International Stadium",
    7: "Narendra Modi Stadium",
    8: "Punjab Cricket Association IS Bindra Stadium",
    9: "Sawai Mansingh Stadium",
    10: "Holkar Cricket Stadium",
    11: "Barabati Stadium",
    12: "Green Park Stadium",
    13: "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    14: "Maharashtra Cricket Association Stadium",
    15: "Saurashtra Cricket Association Stadium",
    16: "Shaheed Veer Narayan Singh International Stadium",
    17: "Himachal Pradesh Cricket Association Stadium",
    18: "JSCA International Stadium Complex"
}

# Routes
@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = bcrypt.hashpw(request.form['password'].encode('utf-8'), bcrypt.gensalt()).decode('utf-8')  # Store as string

        # Check if user already exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists!', 'error')
            return redirect(url_for('register'))

        # Create new user
        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password'].encode('utf-8')

        user = User.query.filter_by(username=username).first()

        if user and bcrypt.checkpw(password, user.password.encode('utf-8')):  # Decode password for verification
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password!', 'error')

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    # Load data
    df = load_data()

    # Create visualizations
    plots = create_visualizations(df)

    return render_template('dashboard.html', plots=plots)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        # Load trained model
        model_path = 'data/trained_model.pkl'
        if not os.path.exists(model_path):
            flash('Model not found! Train the model first.', 'error')
            return redirect(url_for('dashboard'))

        model = joblib.load(model_path)

        # Get form data
        team1 = int(request.form['team1'])
        team2 = int(request.form['team2'])
        venue = int(request.form['venue'])
        team1_rank = float(request.form['team1_rank'])
        team2_rank = float(request.form['team2_rank'])
        team1_win_rate = float(request.form['team1_win_rate'])
        team2_win_rate = float(request.form['team2_win_rate'])
        venue_advantage = float(request.form['venue_advantage'])
        injuries = int(request.form['injuries'])

        # Make prediction
        features = [
            team1_rank,
            team2_rank,
            team1_win_rate,
            team2_win_rate,
            venue_advantage,
            injuries
        ]
        prediction = model.predict([features])[0]
        result = TEAMS.get(team1 if prediction == 1 else team2, "Unknown Team")

        # Pass form data and result back to the template
        return render_template('prediction.html', 
                             result=result,
                             team1=team1,
                             team2=team2,
                             venue=venue,
                             team1_rank=team1_rank,
                             team2_rank=team2_rank,
                             team1_win_rate=team1_win_rate,
                             team2_win_rate=team2_win_rate,
                             venue_advantage=venue_advantage,
                             injuries=injuries,
                             teams=TEAMS,
                             venues=VENUES)

    return render_template('prediction.html', teams=TEAMS, venues=VENUES)

def load_data():
    """Loads historical sports data from CSV."""
    file_path = 'data/historical_sports_data.csv'
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    return pd.DataFrame()

def create_visualizations(df):
    """Generates data visualizations."""
    plots = {}

    if not df.empty:
        # Win/Loss Distribution
        plt.figure(figsize=(10, 6))
        sns.countplot(x='result', data=df)
        plt.title('Win/Loss Distribution')
        buf = BytesIO()
        plt.savefig(buf, format='png')
        plots['result_dist'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()

        # Feature Correlation Heatmap
        plt.figure(figsize=(10, 6))
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
        plt.title('Feature Correlation Heatmap')
        buf = BytesIO()
        plt.savefig(buf, format='png')
        plots['correlation_heatmap'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()

    return plots

if __name__ == '__main__':
    # Create database tables if they don't exist
    with app.app_context():
        db.create_all()

    # Train the model if it doesn't exist
    if not os.path.exists('data/trained_model.pkl'):
        try:
            from utils.model_trainer import train_model
            train_model()
        except ImportError:
            print("Warning: model_trainer module not found. Train the model manually.")

    # Run the app
    app.run(debug=True)