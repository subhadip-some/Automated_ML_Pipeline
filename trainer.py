import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import optuna #a hyperparameter optimization framework
from ydata_profiling import ProfileReport
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import confusion_matrix, classification_report
import joblib



class ML_Model_Trainer:
    def __init__(self,data_path:str, target_col:str,task_type:str):
        self.data_path = data_path
        self.target_col = target_col
        self.task_type = task_type

        self.df = None
        self.X_train,self.X_test,self.y_train,self.y_test = [None]*4
        self.best_rf = None
        self.best_gb = None
        self.ensemble_model = None
        self.linear_model = None


    def load_and_split(self):
        print("[1/6] loading data and encoding...")
        self.df = pd.read_csv(self.data_path)

        X = self.df.drop(columns = [self.target_col])
        y = self.df[self.target_col]

        # One-hot encode categorical features
        X = pd.get_dummies(X)
        if y.dtype == 'object':
            y = LabelEncoder().fit_transform(y)

        self.X_train , self.X_test, self.y_train, self.y_test = train_test_split(
            X,y,test_size = 0.2,random_state = 42
        )

    def eda(self):
        print("[2/6] Generating EDA Report....")
        #ydata-profiling handles the entire statistical breakdown
        profile = ProfileReport(self.df, title = "Automated EDA Report",explorative = True)
        profile.to_file("eda_report.html")
        print("--> EDA Report Saved as 'ed_report.html'")

    def train_linear(self):
        print("[3/5] training your linear model...")
        self.linear_model = LinearRegression()
        self.linear_model.fit(self.X_train,self.y_train)

    def result_for_linear(self):
        print("[4/5] checking linear regression performance pdf....")
        y_pred = self.linear_model.predict(self.X_test)
        mse = mean_squared_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)

        with PdfPages('Linear_regression_result.pdf') as pdf:
            # Page 1: Scatter plot of actual vs predicted
            fig, ax = plt.subplots(figsize=(8,6))
            ax.scatter(self.y_test, y_pred, alpha=0.7, color='blue')
            ax.plot([self.y_test.min(), self.y_test.max()],
                    [self.y_test.min(), self.y_test.max()],
                    'r--', lw=2)
            ax.set_title("Actual vs Predicted - Linear Regression")
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            pdf.savefig(fig)
            plt.close()

            # Page 2: Text metrics
            fig, ax = plt.subplots(figsize=(8,6))
            ax.axis('off')
            metrics_text = f"Linear Regression Performance:\n\nMean Squared Error: {mse:.4f}\nR² Score: {r2:.4f}"
            ax.text(0.1, 0.5, metrics_text,
                    transform=ax.transAxes, fontsize=12,
                    family='monospace', va="center")
            pdf.savefig(fig)
            plt.close()

        print("Results saved as 'linear_regression_results.pdf'")

    def _optimize_rf(self,trial):
        #Define the Hyperparameter Search Space for Optuna
        n_estimators = trial.suggest_int('n_estimators',50,300)
        max_depth = trial.suggest_int('max_depth',3,20)


        model = RandomForestClassifier(n_estimators = n_estimators, max_depth = max_depth,random_state = 42)
        score = cross_val_score(model,self.X_train,self.y_train,cv = 5,scoring='accuracy').mean()
        return score
    
    def tune_model(self):
        print("[3/6] Starting Hyperparameter Tunning (Optuna)... ")
        optuna.logging.set_verbosity(optuna.logging.WARNING) #it controls the logging output level for Optuna’s internal logs.

        #Tune Random Forest
        study_rf = optuna.create_study(direction = 'maximize')
        study_rf.optimize(self._optimize_rf, n_trials = 10)
        self.best_rf = RandomForestClassifier(**study_rf.best_params,random_state=42)

        self.best_gb = GradientBoostingClassifier(n_estimators=100,random_state = 42)

    def train_ensemble(self):
        print("[4/6] Training your classification model....")
        self.ensemble_model = VotingClassifier(
            estimators = [('RF',self.best_rf),('GB',self.best_gb)],
            voting = 'soft'
        )

        self.ensemble_model.fit(self.X_train,self.y_train)

    def generate_result_pdf(self):
        print("[5/6] Generating Confusion matrix pdf....")
        y_pred = self.ensemble_model.predict(self.X_test)

        with PdfPages('model_result.pdf') as pdf:
            #page 1 : confusion matrix
            fig,ax = plt.subplots(figsize=(8,6))
            cm = confusion_matrix(self.y_test,y_pred)
            sns.heatmap(cm, annot = True , fmt = 'd',cmap = 'Blues',ax = ax)
            ax.set_title('Confusion matrix - Ensemble Model')
            ax.set_ylabel('Actual Label')
            ax.set_xlabel('predicted label')
            pdf.savefig(fig)
            plt.close()


            #page 2: Text Metrics Report
            fig,ax = plt.subplots(figsize=(8,6))
            ax.axis('off')
            report_text = classification_report(self.y_test,y_pred)
            ax.text(0.1,0.5,f"Classification Report :\n\n\{report_text}",
                    transform =ax.transAxes,fontsize = 12,family = 'monospace',va = "center")
            pdf.savefig(fig)
            plt.close()

        print("Result save as 'model_result.pdf'")

    def save_model(self):
        if self.task_type == 'classification':
            print("[6/6] Saving the trained model :")
            joblib.dump(self.ensemble_model,'classification_model.joblib')
            print("model saved as 'classification_model.joblib'")
        else:
            print("[5/5] Saving the trained model :")
            joblib.dump(self.linear_model,'linear_model.joblib')
            print("model saved as 'linear_model.joblib'")

    def execute(self):
        self.load_and_split()
        self.eda()
        if self.task_type == 'classification':
            self.tune_model()
            self.train_ensemble()
            self.generate_result_pdf()
            self.save_model()
        elif self.task_type == 'linear':
            self.train_linear()
            self.result_for_linear()
            self.save_model()
        else:
            print("Invalid Input..")
            
    
        print("\n Task Completed")


dataset = input("dataset full name and file should be in csv format:")
target = input("write the target column:")
model_type = input("linear or classification(type in lowercase):")
trainer = ML_Model_Trainer(data_path = dataset,target_col = target,task_type = model_type)
trainer.execute()