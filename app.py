import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any
import asyncio
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')

# Core forecasting imports
from sktime.forecasting.arima import ARIMA
from sktime.forecasting.sarimax import SARIMAX
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.base import BaseForecaster
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WeightedMovingAverageForecaster(BaseForecaster):
    """Weighted Moving Average forecaster compatible with SKTime"""
    
    def __init__(self, window_size: int = 8, weights: Optional[np.ndarray] = None):
        self.window_size = window_size
        self.weights = weights or self._generate_linear_weights()
        super().__init__()
    
    def _generate_linear_weights(self) -> np.ndarray:
        """Generate weights that decrease linearly"""
        return np.arange(1, self.window_size + 1) / sum(range(1, self.window_size + 1))
    
    def _fit(self, y, X=None, fh=None):
        return self
    
    def _predict(self, fh, X=None):
        y_values = self._y.values if hasattr(self._y, 'values') else self._y
        predictions = []
        
        for step in range(len(fh)):
            if len(y_values) >= self.window_size:
                recent_values = y_values[-self.window_size:]
                wma_forecast = float(np.dot(recent_values, self.weights))
                predictions.append(wma_forecast)
                y_values = np.append(y_values, wma_forecast)
            else:
                predictions.append(float(np.mean(y_values)))
        
        return pd.Series(
            predictions, 
            index=fh.to_absolute_index(self.cutoff)
        )

class ConfidenceIntervalCalculator:
    """Calculates confidence intervals using various methods"""
    
    def __init__(self):
        self.methods = ['bootstrap', 'gaussian', 'quantile']
    
    def calculate_intervals(self, 
                          model, 
                          training_data: pd.Series,
                          predictions: pd.Series,
                          confidence_levels: List[float],
                          method: str = 'bootstrap') -> Dict:
        """Calculate prediction intervals using the chosen method"""
        
        intervals = {}
        
        # Calculate residuals for interval estimation
        try:
            # Create a forecast horizon for in-sample predictions
            fh = np.arange(1, min(len(training_data), 52) + 1)
            in_sample_pred = model.predict(fh=fh)
            
            # Align with training data
            if len(in_sample_pred) > len(training_data):
                in_sample_pred = in_sample_pred[:len(training_data)]
            elif len(in_sample_pred) < len(training_data):
                # Use the last available values for residual calculation
                residuals = training_data.values[-len(in_sample_pred):] - in_sample_pred.values
            else:
                residuals = training_data.values - in_sample_pred.values
        except Exception as e:
            logger.warning(f"Could not calculate in-sample predictions: {e}")
            # Fallback: use basic residuals from differences
            residuals = np.diff(training_data.values)
        
        for confidence_level in confidence_levels:
            if method == 'bootstrap':
                lower, upper = self._bootstrap_intervals(
                    predictions.values, residuals, confidence_level
                )
            elif method == 'gaussian':
                lower, upper = self._gaussian_intervals(
                    predictions.values, residuals, confidence_level
                )
            else:  # quantile
                lower, upper = self._quantile_intervals(
                    predictions.values, residuals, confidence_level
                )
            
            intervals[confidence_level] = {
                'lower': pd.Series(lower, index=predictions.index),
                'upper': pd.Series(upper, index=predictions.index)
            }
        
        return intervals
    
    def _bootstrap_intervals(self, 
                           predictions: np.ndarray,
                           residuals: np.ndarray,
                           confidence_level: float,
                           n_bootstrap: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Bootstrap confidence intervals"""
        
        bootstrap_predictions = []
        for _ in range(n_bootstrap):
            bootstrap_residuals = np.random.choice(
                residuals, size=len(predictions), replace=True
            )
            bootstrap_predictions.append(predictions + bootstrap_residuals)
        
        bootstrap_array = np.array(bootstrap_predictions)
        alpha = 1 - confidence_level
        
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = np.percentile(bootstrap_array, lower_percentile, axis=0)
        upper_bound = np.percentile(bootstrap_array, upper_percentile, axis=0)
        
        return lower_bound, upper_bound
    
    def _gaussian_intervals(self,
                          predictions: np.ndarray,
                          residuals: np.ndarray,
                          confidence_level: float) -> Tuple[np.ndarray, np.ndarray]:
        """Gaussian confidence intervals"""
        
        std_error = np.std(residuals)
        alpha = 1 - confidence_level
        z_score = stats.norm.ppf(1 - alpha / 2)
        margin = z_score * std_error
        
        lower_bound = predictions - margin
        upper_bound = predictions + margin
        
        return lower_bound, upper_bound
    
    def _quantile_intervals(self,
                          predictions: np.ndarray,
                          residuals: np.ndarray,
                          confidence_level: float) -> Tuple[np.ndarray, np.ndarray]:
        """Quantile-based confidence intervals"""
        
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_margin = np.percentile(np.abs(residuals), lower_percentile)
        upper_margin = np.percentile(np.abs(residuals), upper_percentile)
        
        lower_bound = predictions - upper_margin
        upper_bound = predictions + upper_margin
        
        return lower_bound, upper_bound

class ForecastEvaluator:
    """Evaluates time series forecasts using many metrics"""
    
    def __init__(self):
        self.metrics = {
            'mape': self._calculate_mape,
            'wmape': self._calculate_wmape,
            'mae': self._calculate_mae,
            'rmse': self._calculate_rmse,
            'mase': self._calculate_mase,
            'directional_accuracy': self._calculate_directional_accuracy
        }
    
    def check_models(self, 
                       model_results: Dict,
                       historical_data: pd.Series,
                       validation_split: float = 0.2) -> Dict:
        """Check all models using standard performance metrics"""
        
        # Create validation split
        split_point = int(len(historical_data) * (1 - validation_split))
        train_data = historical_data.iloc[:split_point]
        validation_data = historical_data.iloc[split_point:]
        
        evaluation_results = {}
        
        for model_name, result in model_results.items():
            if result['status'] != 'success':
                continue
            
            try:
                # Re-fit model on training part
                model = result['model_object']
                model.fit(train_data)
                
                # Generate predictions for validation period
                val_predictions = model.predict(fh=np.arange(1, len(validation_data) + 1))
                
                # Compute all metrics
                model_metrics = {}
                for metric_name, metric_func in self.metrics.items():
                    if metric_name == 'mase':
                        model_metrics[metric_name] = metric_func(
                            validation_data.values, 
                            val_predictions.values,
                            train_data.values
                        )
                    else:
                        model_metrics[metric_name] = metric_func(
                            validation_data.values, 
                            val_predictions.values
                        )
                
                evaluation_results[model_name] = {
                    'metrics': model_metrics,
                    'validation_predictions': val_predictions,
                    'rank_score': self._calculate_rank_score(model_metrics)
                }
                
            except Exception as e:
                logger.error(f"Evaluation failed for {model_name}: {str(e)}")
                evaluation_results[model_name] = {
                    'error': str(e),
                    'rank_score': float('inf')
                }
        
        # Rank models
        ranked_models = sorted(
            evaluation_results.items(),
            key=lambda x: x[1].get('rank_score', float('inf'))
        )
        
        return {
            'individual_results': evaluation_results,
            'ranking': ranked_models,
            'best_model': {
                'name': ranked_models[0][0],
                'metrics': ranked_models[0][1]['metrics']
            } if ranked_models else None
        }
    
    def _calculate_mape(self, actual: np.ndarray, forecast: np.ndarray) -> float:
        """Calculate MAPE with error handling"""
        return self._calculate_wmape(actual, forecast)
    
    def _calculate_wmape(self, actual: np.ndarray, forecast: np.ndarray) -> float:
        """Calculate Weighted MAPE (more robust than standard MAPE)"""
        return np.sum(np.abs(actual - forecast)) / np.sum(np.abs(actual)) * 100
    
    def _calculate_mae(self, actual: np.ndarray, forecast: np.ndarray) -> float:
        """Calculate Mean Absolute Error"""
        return np.mean(np.abs(actual - forecast))
    
    def _calculate_rmse(self, actual: np.ndarray, forecast: np.ndarray) -> float:
        """Calculate Root Mean Square Error"""
        return np.sqrt(np.mean((actual - forecast) ** 2))
    
    def _calculate_mase(self, actual: np.ndarray, forecast: np.ndarray, training_data: np.ndarray) -> float:
        """Compute error scaled by mean absolute values from training data"""
        mae = np.mean(np.abs(actual - forecast))
        
        # Use seasonal naive approach for weekly data
        if len(training_data) > 52:
            naive_mae = np.mean(np.abs(training_data[52:] - training_data[:-52]))
        else:
            naive_mae = np.mean(np.abs(np.diff(training_data)))
        
        return mae / naive_mae if naive_mae > 0 else float('inf')
    
    def _calculate_directional_accuracy(self, actual: np.ndarray, forecast: np.ndarray) -> float:
        """Calculate directional accuracy percentage"""
        if len(actual) < 2:
            return 0.0
        
        actual_direction = np.sign(np.diff(actual))
        forecast_direction = np.sign(np.diff(forecast))
        
        return np.mean(actual_direction == forecast_direction) * 100
    
    def _calculate_rank_score(self, metrics: Dict[str, float]) -> float:
        """Compute joint ranking score (lower values are better)"""
        weights = {
            'wmape': 0.4,
            'mae': 0.2,
            'rmse': 0.2,
            'mase': 0.2
        }
        
        score = 0
        for metric, weight in weights.items():
            if metric in metrics:
                score += metrics[metric] * weight
        
        return score

class ModelExecutor:
    """Manages single model runs with error handling"""
    
    def __init__(self, model_config: Dict, model_name: str):
        self.model_config = model_config
        self.model_name = model_name
        self.logger = logging.getLogger(__name__)
        self.ci_calculator = ConfidenceIntervalCalculator()
    
    async def execute_model(self, 
                          data: pd.Series,
                          exog_data: Optional[Tuple[pd.DataFrame, pd.DataFrame]],
                          forecast_horizon: int,
                          confidence_levels: List[float]) -> Dict:
        """Run one model with complete error handling"""
        
        try:
            # Initialize model
            if self.model_name in ['arima', 'sarimax']:
                model = self._create_statistical_model()
            elif self.model_name in ['catboost', 'lightgbm', 'xgboost']:
                model = self._create_ml_model()
            else:  # WMA
                model = self._create_wma_model()
            
            # Fit model with/without exogenous variables
            if exog_data is not None and self.model_name in ['sarimax', 'catboost', 'lightgbm', 'xgboost']:
                exog_train, exog_future = exog_data
                model.fit(data, X=exog_train)
                
                # Generate forecasts
                point_forecast = model.predict(
                    fh=np.arange(1, forecast_horizon + 1),
                    X=exog_future
                )
            else:
                model.fit(data)
                point_forecast = model.predict(fh=np.arange(1, forecast_horizon + 1))
            
            # Calculate confidence intervals
            confidence_intervals = self.ci_calculator.calculate_intervals(
                model, data, point_forecast, confidence_levels
            )
            
            # Calculate in-sample metrics for validation
            in_sample_metrics = self._calculate_in_sample_metrics(model, data)
            
            return {
                'model_name': self.model_name,
                'point_forecast': point_forecast,
                'confidence_intervals': confidence_intervals,
                'model_object': model,
                'metrics': in_sample_metrics,
                'status': 'success'
            }
            
        except Exception as e:
            self.logger.error(f"Model {self.model_name} failed: {str(e)}")
            
            return {
                'model_name': self.model_name,
                'error': str(e),
                'status': 'failed'
            }
    
    def _create_statistical_model(self):
        """Create statistical model (ARIMA/SARIMAX)"""
        model_class = self.model_config['class']
        params = self.model_config['params']
        return model_class(**params)
    
    def _create_ml_model(self):
        """Create machine learning model"""
        return self.model_config['class'](**self.model_config['params'])
    
    def _create_wma_model(self):
        """Create weighted moving average model"""
        return self.model_config['class'](**self.model_config['params'])
    
    def _calculate_in_sample_metrics(self, model, data: pd.Series) -> Dict:
        """Calculate in-sample fit metrics"""
        try:
            # Generate in-sample predictions
            fh = np.arange(1, min(len(data), 20) + 1)  # Limited horizon for in-sample
            predictions = model.predict(fh=fh)
            
            # Calculate metrics on available data
            actual_values = data.values[-len(predictions):]
            pred_values = predictions.values
            
            return {
                'in_sample_mae': mean_absolute_error(actual_values, pred_values),
                'in_sample_rmse': np.sqrt(mean_squared_error(actual_values, pred_values)),
                'in_sample_mape': np.mean(np.abs((actual_values - pred_values) / actual_values)) * 100
            }
        except Exception as e:
            logger.warning(f"Could not calculate in-sample metrics: {e}")
            return {'in_sample_mae': 0, 'in_sample_rmse': 0, 'in_sample_mape': 0}

class MultivariateForecastingService:
    """Main forecasting service class"""
    
    def __init__(self, max_workers: int = 5):
        self.max_workers = max_workers
        self.logger = logging.getLogger(__name__)
        
        # Model configurations
        self.model_configs = {
            'arima': {
                'class': ARIMA,
                'params': {'order': (2, 1, 2), 'seasonal_order': (1, 1, 1, 52)}
            },
            'sarimax': {
                'class': SARIMAX,
                'params': {'order': (1, 1, 1), 'seasonal_order': (1, 1, 1, 52)}
            },
            'catboost': {
                'class': make_reduction,
                'params': {
                    'estimator': CatBoostRegressor(
                        iterations=200,
                        learning_rate=0.1,
                        verbose=False,
                        random_state=42
                    ),
                    'window_length': 12,
                    'strategy': 'recursive'
                }
            },
            'lightgbm': {
                'class': make_reduction,
                'params': {
                    'estimator': LGBMRegressor(
                        n_estimators=200,
                        learning_rate=0.1,
                        verbose=-1,
                        random_state=42
                    ),
                    'window_length': 12,
                    'strategy': 'recursive'
                }
            },
            'xgboost': {
                'class': make_reduction,
                'params': {
                    'estimator': XGBRegressor(
                        n_estimators=200,
                        learning_rate=0.1,
                        max_depth=6,
                        random_state=42,
                        verbosity=0
                    ),
                    'window_length': 12,
                    'strategy': 'recursive'
                }
            },
            'wma': {
                'class': WeightedMovingAverageForecaster,
                'params': {'window_size': 8}
            }
        }
        
        self.evaluator = ForecastEvaluator()
    
    def load_data_from_excel(self, file_path: str) -> Tuple[pd.Series, pd.DataFrame]:
        """Load and prepare data from Excel file"""
        try:
            # Read the Excel file
            df = pd.read_excel(file_path)
            
            logger.info(f"Loaded data with shape: {df.shape}")
            logger.info(f"Columns: {df.columns.tolist()}")
            
            # Convert Date column to datetime
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
            # Extract target variable (Actual Order)
            target_series = df['Actual Order']
            
            # Extract exogenous variables
            exog_columns = ['Phone', 'Chat', 'Case Type 1', 'Case Type 2', 
                           'Case Type 3', 'Case Type 4', 'Case Type 5', 'Case Type 6']
            exog_vars = df[exog_columns]
            
            # Handle missing values
            target_series = target_series.fillna(method='ffill').fillna(method='bfill')
            exog_vars = exog_vars.fillna(method='ffill').fillna(method='bfill')
            
            logger.info(f"Target series length: {len(target_series)}")
            logger.info(f"Exogenous variables shape: {exog_vars.shape}")
            
            return target_series, exog_vars
            
        except Exception as e:
            logger.error(f"Error loading data from Excel: {str(e)}")
            raise
    
    def _prepare_weekly_data(self, data: pd.Series, frequency: str = 'W-MON') -> pd.Series:
        """Prepare weekly data with proper Monday-based frequency"""
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")
        
        # Clean and convert string values to numeric if needed
        if data.dtype == 'object':
            data = data.str.replace(',', '').astype(float)
        
        # Convert to weekly frequency if needed
        if not hasattr(data.index, 'freq') or data.index.freq != frequency:
            data = data.resample(frequency).mean()
        
        # Convert to PeriodIndex for SKTime compatibility
        data.index = data.index.to_period(frequency)
        
        # Handle missing values
        data = data.interpolate(method='linear')
        
        return data
    
    def _prepare_exogenous_data(self, exog_vars: pd.DataFrame, forecast_horizon: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare exogenous variables for training and forecasting"""
        # Current exogenous data
        exog_current = exog_vars.copy()
        exog_current.index = exog_current.index.to_period('W-MON')
        
        # Future exogenous data (forward-fill strategy)
        future_periods = pd.period_range(
            start=exog_current.index[-1] + 1,
            periods=forecast_horizon,
            freq='W-MON'
        )
        
        exog_future = pd.DataFrame(
            data=np.tile(exog_current.iloc[-1].values, (forecast_horizon, 1)),
            columns=exog_current.columns,
            index=future_periods
        )
        
        return exog_current, exog_future
    
    async def _run_models_parallel(self,
                                 data: pd.Series,
                                 exog_data: Optional[Tuple[pd.DataFrame, pd.DataFrame]],
                                 forecast_horizon: int,
                                 models_to_run: List[str],
                                 confidence_levels: List[float]) -> Dict:
        """Run many models in parallel"""
        
        loop = asyncio.get_event_loop()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            tasks = []
            
            for model_name in models_to_run:
                if model_name in self.model_configs:
                    model_executor = ModelExecutor(
                        self.model_configs[model_name], 
                        model_name
                    )
                    
                    task = loop.run_in_executor(
                        executor,
                        lambda me=model_executor: asyncio.run(
                            me.execute_model(data, exog_data, forecast_horizon, confidence_levels)
                        )
                    )
                    tasks.append((model_name, task))
            
            # Wait for all tasks to complete
            results = {}
            for model_name, task in tasks:
                try:
                    result = await task
                    results[model_name] = result
                except Exception as e:
                    logger.error(f"Error in parallel execution for {model_name}: {str(e)}")
                    results[model_name] = {
                        'model_name': model_name,
                        'error': str(e),
                        'status': 'failed'
                    }
        
        return results
    
    def _create_ensemble_forecast(self, model_results: Dict, evaluation_results: Dict) -> Dict:
        """Create ensemble forecast from successful models"""
        successful_models = {k: v for k, v in model_results.items() if v['status'] == 'success'}
        
        if len(successful_models) < 2:
            # If less than 2 successful models, return the best one
            if successful_models:
                best_model = list(successful_models.values())[0]
                return {
                    'forecast': best_model['point_forecast'],
                    'intervals': best_model['confidence_intervals'],
                    'weights': {best_model['model_name']: 1.0}
                }
            else:
                return {'forecast': [], 'intervals': {}, 'weights': {}}
        
        # Calculate weights based on evaluation performance (inverse of rank score)
        weights = {}
        total_inverse_score = 0
        
        for model_name, result in successful_models.items():
            if model_name in evaluation_results['individual_results']:
                rank_score = evaluation_results['individual_results'][model_name].get('rank_score', float('inf'))
                if rank_score != float('inf') and rank_score > 0:
                    inverse_score = 1.0 / rank_score
                    weights[model_name] = inverse_score
                    total_inverse_score += inverse_score
        
        # Normalize weights
        if total_inverse_score > 0:
            for model_name in weights:
                weights[model_name] /= total_inverse_score
        else:
            # Equal weights if no valid scores
            equal_weight = 1.0 / len(successful_models)
            weights = {name: equal_weight for name in successful_models.keys()}
        
        # Create ensemble forecast
        ensemble_forecast = None
        ensemble_intervals = {}
        
        for model_name, weight in weights.items():
            model_forecast = successful_models[model_name]['point_forecast']
            
            if ensemble_forecast is None:
                ensemble_forecast = weight * model_forecast
            else:
                ensemble_forecast += weight * model_forecast
            
            # Ensemble confidence intervals (simplified approach)
            for level, intervals in successful_models[model_name]['confidence_intervals'].items():
                if level not in ensemble_intervals:
                    ensemble_intervals[level] = {
                        'lower': weight * intervals['lower'],
                        'upper': weight * intervals['upper']
                    }
                else:
                    ensemble_intervals[level]['lower'] += weight * intervals['lower']
                    ensemble_intervals[level]['upper'] += weight * intervals['upper']
        
        return {
            'forecast': ensemble_forecast,
            'intervals': ensemble_intervals,
            'weights': weights
        }
    
    def _format_service_output(self,
                             model_results: Dict,
                             evaluation_results: Dict,
                             ensemble_forecast: Dict,
                             historical_data: pd.Series,
                             forecast_horizon: int,
                             confidence_levels: List[float]) -> Dict:
        """Format comprehensive service output"""
        
        # Generate forecast dates
        last_date = historical_data.index[-1]
        forecast_dates = pd.period_range(
            start=last_date + 1,
            periods=forecast_horizon,
            freq='W-MON'
        ).to_timestamp()
        
        # Prepare individual model forecasts
        model_forecasts = {}
        for model_name, result in model_results.items():
            if result['status'] == 'success':
                model_forecasts[model_name] = {
                    'point_forecast': result['point_forecast'].tolist(),
                    'confidence_intervals': {
                        str(level): {
                            'lower': result['confidence_intervals'][level]['lower'].tolist(),
                            'upper': result['confidence_intervals'][level]['upper'].tolist()
                        } for level in confidence_levels
                    },
                    'metrics': result['metrics']
                }
        
        # Format the comprehensive output
        output = {
            'metadata': {
                'forecast_dates': [d.isoformat() for d in forecast_dates],
                'historical_data_end': historical_data.index[-1].strftime('%Y-%m-%d'),
                'forecast_horizon': forecast_horizon,
                'frequency': 'W-MON',
                'confidence_levels': confidence_levels,
                'generation_timestamp': pd.Timestamp.now().isoformat()
            },
            'model_forecasts': model_forecasts,
            'evaluation_metrics': evaluation_results,
            'best_model': evaluation_results.get('best_model', {}),
            'ensemble_forecast': {
                'point_forecast': ensemble_forecast.get('forecast', pd.Series()).tolist() if hasattr(ensemble_forecast.get('forecast', []), 'tolist') else ensemble_forecast.get('forecast', []),
                'confidence_intervals': {
                    str(level): {
                        'lower': intervals['lower'].tolist() if hasattr(intervals['lower'], 'tolist') else intervals['lower'],
                        'upper': intervals['upper'].tolist() if hasattr(intervals['upper'], 'tolist') else intervals['upper']
                    } for level, intervals in ensemble_forecast.get('intervals', {}).items()
                },
                'model_weights': ensemble_forecast.get('weights', {})
            },
            'service_diagnostics': {
                'models_successful': len([r for r in model_results.values() if r['status'] == 'success']),
                'models_failed': len([r for r in model_results.values() if r['status'] == 'failed']),
                'data_length': len(historical_data)
            }
        }
        
        return output
    
    async def forecast_multimodel(self,
                                data: pd.Series,
                                exog_vars: Optional[pd.DataFrame] = None,
                                forecast_horizon: int = 12,
                                frequency: str = 'W-MON',
                                selected_models: Optional[List[str]] = None,
                                confidence_levels: List[float] = [0.8, 0.95],
                                include_historical: bool = True) -> Dict:
        """Main forecasting method using multiple models simultaneously
        
        Args:
            include_historical: If True, includes historical predictions alongside forecasts
        """
        
        logger.info("Starting multimodel forecasting...")
        
        # Validate and prepare data
        data_prepared = self._prepare_weekly_data(data, frequency)
        exog_prepared = self._prepare_exogenous_data(exog_vars, forecast_horizon) if exog_vars is not None else None
        
        # Select models to run
        models_to_run = selected_models or list(self.model_configs.keys())
        logger.info(f"Running models: {models_to_run}")
        
        # Run models in parallel
        model_results = await self._run_models_parallel(
            data_prepared, 
            exog_prepared, 
            forecast_horizon,
            models_to_run,
            confidence_levels
        )
        
        logger.info(f"Model execution completed. Successful models: {len([r for r in model_results.values() if r['status'] == 'success'])}")
        
        # Evaluate and rank models
        evaluation_results = self.evaluator.check_models(model_results, data_prepared)
        
        # Generate ensemble forecast only if more than one successful model
        successful_models = {k: v for k, v in model_results.items() if v['status'] == 'success'}
        if len(successful_models) > 1:
            ensemble_forecast = self._create_ensemble_forecast(model_results, evaluation_results)
        else:
            ensemble_forecast = {'forecast': [], 'intervals': {}, 'weights': {}}
        
        # Format final output - focusing on selected models
        output = self._format_service_output(
            model_results, 
            evaluation_results, 
            ensemble_forecast,
            data_prepared,
            forecast_horizon,
            confidence_levels
        )

        # Add historical predictions if requested
        if include_historical:
            historical_predictions = {}
            for model_name, result in model_results.items():
                if result['status'] == 'success':
                    # Generate historical predictions
                    fh = np.arange(1, len(data_prepared) + 1)
                    if exog_prepared is not None and model_name in ['sarimax', 'catboost', 'lightgbm', 'xgboost']:
                        historical_pred = result['model_object'].predict(fh=fh, X=exog_prepared[0])
                    else:
                        historical_pred = result['model_object'].predict(fh=fh)
                    historical_predictions[model_name] = {
                        'dates': data_prepared.index.to_timestamp().strftime('%Y-%m-%d').tolist(),
                        'values': historical_pred.tolist(),
                        'actuals': data_prepared.tolist()
                    }

            output['historical_predictions'] = historical_predictions

        return output

# Example usage and testing function
async def run_forecasting_example():
    """Example showing how to use the forecasting service"""
    
    # Initialize the forecasting service
    logger.info("Initializing the forecasting service...")
    service = MultivariateForecastingService(max_workers=3)
    
    try:
        # Load data from Excel file
        target_series, exog_vars = service.load_data_from_excel('new_sample_actual.xlsx')
        
        # Print data info
        print(f"Data loaded successfully!")
        print(f"Target series shape: {target_series.shape}")
        print(f"Date range: {target_series.index.min()} to {target_series.index.max()}")
        print(f"Exogenous variables shape: {exog_vars.shape}")
        print(f"Exogenous variables: {exog_vars.columns.tolist()}")
        
        # Let user select models (for demo, we'll select a few)
        available_models = ['arima', 'sarimax', 'catboost', 'lightgbm', 'xgboost', 'wma']
        selected_models = ['arima', 'lightgbm', 'xgboost', 'wma']  # User selection
        
        print(f"\nAvailable models: {available_models}")
        print(f"Selected models for forecasting: {selected_models}")
        
        # Run forecasting
        print("\n" + "="*50)
        print("STARTING MULTIVARIATE FORECASTING")
        print("="*50)
        
        results = await service.forecast_multimodel(
            data=target_series,
            exog_vars=exog_vars,
            forecast_horizon=12,  # 12 weeks ahead
            frequency='W-MON',
            selected_models=selected_models,
            confidence_levels=[0.8, 0.95]
        )
        
        # Display results
        print("\n" + "="*50)
        print("FORECASTING RESULTS")
        print("="*50)
        
        print(f"\nMetadata:")
        print(f"- Forecast horizon: {results['metadata']['forecast_horizon']} weeks")
        print(f"- Forecast dates: {results['metadata']['forecast_dates'][0]} to {results['metadata']['forecast_dates'][-1]}")
        print(f"- Confidence levels: {results['metadata']['confidence_levels']}")
        
        print(f"\nService Diagnostics:")
        print(f"- Models successful: {results['service_diagnostics']['models_successful']}")
        print(f"- Models failed: {results['service_diagnostics']['models_failed']}")
        print(f"- Historical data length: {results['service_diagnostics']['data_length']}")
        
        # Display individual model forecasts
        print(f"\n" + "-"*40)
        print("INDIVIDUAL MODEL FORECASTS")
        print("-"*40)
        
        for model_name, forecast_data in results['model_forecasts'].items():
            print(f"\n{model_name.upper()} Model:")
            print(f"Point Forecast (first 5 periods): {forecast_data['point_forecast'][:5]}")
            
            # Display confidence intervals
            for conf_level, intervals in forecast_data['confidence_intervals'].items():
                print(f"  {conf_level} Confidence Interval:")
                print(f"    Lower bound (first 5): {intervals['lower'][:5]}")
                print(f"    Upper bound (first 5): {intervals['upper'][:5]}")
            
            print(f"  Model Metrics:")
            for metric, value in forecast_data['metrics'].items():
                print(f"    {metric}: {value:.4f}")
        
        # Display evaluation results if available
        if results['evaluation_metrics'] and results['evaluation_metrics']['best_model']:
            print(f"\n" + "-"*40)
            print("MODEL EVALUATION RESULTS")
            print("-"*40)
            
            best_model = results['evaluation_metrics']['best_model']
            print(f"Best performing model: {best_model['name']}")
            print(f"Best model metrics:")
            for metric, value in best_model['metrics'].items():
                print(f"  {metric}: {value:.4f}")
            
            print(f"\nModel Rankings:")
            for i, (model_name, eval_data) in enumerate(results['evaluation_metrics']['ranking'][:3], 1):
                if 'metrics' in eval_data:
                    wmape = eval_data['metrics'].get('wmape', 'N/A')
                    print(f"  {i}. {model_name} (WMAPE: {wmape})")
        
        # Display ensemble forecast if available
        if results['ensemble_forecast']['point_forecast']:
            print(f"\n" + "-"*40)
            print("ENSEMBLE FORECAST")
            print("-"*40)
            
            ensemble_forecast = results['ensemble_forecast']['point_forecast']
            print(f"Ensemble forecast (first 5 periods): {ensemble_forecast[:5]}")
            
            print(f"Model weights in ensemble:")
            for model, weight in results['ensemble_forecast']['model_weights'].items():
                print(f"  {model}: {weight:.3f}")
            
            # Display ensemble confidence intervals
            for conf_level, intervals in results['ensemble_forecast']['confidence_intervals'].items():
                print(f"  {conf_level} Ensemble Confidence Interval:")
                print(f"    Lower bound (first 5): {intervals['lower'][:5]}")
                print(f"    Upper bound (first 5): {intervals['upper'][:5]}")
        
        print(f"\n" + "="*50)
        print("FORECASTING COMPLETED SUCCESSFULLY")
        print("="*50)
        
        return results
        
    except Exception as e:
        print(f"Error in forecasting: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# Simplified main execution function
async def main(selected_models=None, forecast_horizon=12):
        """Main function that takes model selection and forecast horizon as inputs"""
    
    # Initialize service
    service = MultivariateForecastingService(max_workers=3)
    
    try:
        # Load data
        target_series, exog_vars = service.load_data_from_excel('new_sample_actual.xlsx')
        
        # Run forecasting with provided parameters
        results = await service.forecast_multimodel(
            data=target_series,
            exog_vars=exog_vars,
            forecast_horizon=forecast_horizon,
            frequency='W-MON',
            selected_models=selected_models,
            confidence_levels=[0.8, 0.95]
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Error in main forecasting: {str(e)}")
        raise

def print_formatted_results(results, selected_models):
        """Display results in a clear, organized format"""
    
    print(f"\n" + "="*60)
    print("FORECASTING RESULTS SUMMARY")
    print("="*60)
    
    # Print metadata
    metadata = results['metadata']
    print(f"📊 Forecast Period: {metadata['forecast_dates'][0][:10]} to {metadata['forecast_dates'][-1][:10]}")
    print(f"📈 Forecast Horizon: {metadata['forecast_horizon']} weeks")
    print(f"🎯 Target Variable: Actual Order")
    print(f"📋 Models Used: {', '.join(selected_models)}")
    
    # Print diagnostics
    diagnostics = results['service_diagnostics']
    print(f"✅ Successful Models: {diagnostics['models_successful']}")
    print(f"❌ Failed Models: {diagnostics['models_failed']}")
    
    # Print individual model results
    print(f"\n" + "="*60)
    print("DETAILED FORECASTS BY MODEL")
    print("="*60)
    
    for model_name in selected_models:
        if model_name in results['model_forecasts']:
            model_data = results['model_forecasts'][model_name]
            
            print(f"\n🔹 {model_name.upper()} MODEL")
            print(f"   Point Forecast (Next 5 weeks): {[f'{x:.2f}' for x in model_data['point_forecast'][:5]]}")
            
            # Show confidence intervals
            for conf_level, intervals in model_data['confidence_intervals'].items():
                conf_pct = int(float(conf_level) * 100)
                print(f"   {conf_pct}% Confidence Interval:")
                print(f"     Lower: {[f'{x:.2f}' for x in intervals['lower'][:5]]}")
                print(f"     Upper: {[f'{x:.2f}' for x in intervals['upper'][:5]]}")
            
            print(f"   Model Performance:")
            for metric, value in model_data['metrics'].items():
                print(f"     {metric}: {value:.4f}")
        else:
            print(f"\n❌ {model_name.upper()} MODEL - FAILED")
    
    # Print ensemble results if available
    if results['ensemble_forecast']['point_forecast']:
        print(f"\n" + "="*60)
        print("ENSEMBLE FORECAST (Combined Models)")
        print("="*60)
        
        ensemble = results['ensemble_forecast']
        print(f"🔄 Ensemble Forecast (Next 5 weeks): {[f'{x:.2f}' for x in ensemble['point_forecast'][:5]]}")
        
        print(f"⚖️  Model Weights:")
        for model, weight in ensemble['model_weights'].items():
            print(f"     {model}: {weight:.3f}")
        
        for conf_level, intervals in ensemble['confidence_intervals'].items():
            conf_pct = int(float(conf_level) * 100)
            print(f"   {conf_pct}% Ensemble Confidence Interval:")
            print(f"     Lower: {[f'{x:.2f}' for x in intervals['lower'][:5]]}")
            print(f"     Upper: {[f'{x:.2f}' for x in intervals['upper'][:5]]}")

# Run the service
if __name__ == "__main__":
    # For non-interactive testing
    # asyncio.run(run_forecasting_example())
    
    # For interactive use
    try:
        asyncio.run(main())
    except Exception as e:
        logger.error(f"Error running main: {str(e)}")
        raise
