import numpy as np
import random
import math

class VirtualEnvironment:
    def __init__(self):
        self.sim_time = 0.0  # Ground Truth Time in seconds
        
    def advance_time(self, seconds):
        self.sim_time += seconds

class ComprehensiveIoTDevice:
    def __init__(self, env, device_id, config=None):
        self.env = env
        self.device_id = device_id
        self.local_time = 0.0
        
        if config:
            self._apply_manual_config(config)
        else:
            self._generate_random_profile()

    def _apply_manual_config(self, config):
        self.quality = config.get('quality', 'manual_custom')
        self.base_drift_ppm = config.get('base_drift_ppm', 0.0)
        self.turnover_temp = config.get('turnover_temp', 25.0)
        self.beta = config.get('beta', -0.034 / 1_000_000)
        self.start_voltage = config.get('start_voltage', 3.3)
        self.end_voltage = config.get('end_voltage', 2.7)
        self.voltage_coeff = config.get('voltage_coeff', 0.5 / 1_000_000)
        self.aging_rate_per_day = config.get('aging_rate_per_day', 0.01 / 1_000_000)

    def _generate_random_profile(self):
        self.quality = random.choice(['low_cost_sensor', 'standard_device', 'high_end_robot'])
        
        if self.quality == 'low_cost_sensor':
            self.base_drift_ppm = random.uniform(5, 15) 
            self.beta = random.uniform(-0.05, -0.04) / 1_000_000 
        elif self.quality == 'standard_device':
            self.base_drift_ppm = random.uniform(1, 4)
            self.beta = -0.034 / 1_000_000 
        else: # high_end_robot
            self.base_drift_ppm = random.uniform(0.1, 0.8)
            self.beta = random.uniform(-0.02, -0.01) / 1_000_000 
            
        self.turnover_temp = 25.0 
        self.start_voltage = 3.3
        self.end_voltage = 2.7
        self.voltage_coeff = 0.5 / 1_000_000 
        self.aging_rate_per_day = 0.01 / 1_000_000 
        
    def _get_current_voltage(self, total_sim_days):
        drain_progress = min(1.0, self.env.sim_time / (total_sim_days * 86400))
        # Non-linear LiPo battery discharge curve
        curve = 1.0 - (math.atan((drain_progress - 0.8) * 10) + (math.pi / 2)) / math.pi
        return self.end_voltage + (self.start_voltage - self.end_voltage) * curve

    def sleep_and_drift(self, sleep_duration_sec, total_sim_days):
        # 1. Logarithmic Aging
        days_elapsed = max(1, self.env.sim_time / 86400)
        aging_drift_rate = self.aging_rate_per_day * math.log(days_elapsed)
        
        # 2. Voltage Sag
        current_volt = self._get_current_voltage(total_sim_days)
        volt_drift_rate = self.voltage_coeff * (self.start_voltage - current_volt)
        
        # 3. Integral Calculus for Temperature (1-hour chunks)
        temp_drift_total_sec = 0
        chunks = int(sleep_duration_sec // 3600)
        current_sim_time = self.env.sim_time
        
        for _ in range(chunks):
            temp = 25.0 + 10 * np.sin((2 * np.pi * current_sim_time) / 86400)
            rate = self.beta * ((temp - self.turnover_temp) ** 2)
            temp_drift_total_sec += rate * 3600
            current_sim_time += 3600

        # 4. Total Drift Calculation
        base_rate = self.base_drift_ppm / 1_000_000
        static_drift_seconds = sleep_duration_sec * (base_rate + volt_drift_rate + aging_drift_rate)
        total_drift_seconds = static_drift_seconds + temp_drift_total_sec
        
        # Apply to local clock
        random_jitter = random.gauss(0, 0.000005 * (sleep_duration_sec / 3600)) 
        self.local_time += sleep_duration_sec + total_drift_seconds + random_jitter
        self.env.advance_time(sleep_duration_sec)
        
        # Snapshot for Telemetry
        final_temp = 25.0 + 10 * np.sin((2 * np.pi * self.env.sim_time) / 86400)
        cpu_wake_temp = final_temp + random.uniform(1.0, 3.0)
        return round(cpu_wake_temp, 2), round(self._get_current_voltage(total_sim_days), 3)