# synthetic_battery_data_generator.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_ocv_curve(soc):
    """
    Generate realistic Open Circuit Voltage as function of SoC
    Based on typical lithium-ion battery OCV characteristics
    """
    # Polynomial approximation of realistic OCV curve
    # Voltage typically ranges from ~3.0V (empty) to ~4.2V (full)
    ocv = (3.0 + 1.2 * soc - 0.3 * soc**2 + 0.2 * soc**3 - 0.1 * soc**4)
    return np.clip(ocv, 2.8, 4.3)

def generate_discharge_cycle(
    cycle_number,
    C_rate,
    nominal_capacity=1.86,
    initial_soc=1.0,
    final_soc=0.15,
    temperature=25.0,
    resistance=0.08,
    sampling_rate=1.0,
    soh=1.0,
    add_noise=True
):
    """
    Generate a single realistic discharge cycle
    
    Parameters:
    - cycle_number: Cycle identifier
    - C_rate: Discharge rate (e.g., 1.0 = 1C)
    - nominal_capacity: Battery capacity in Ah
    - initial_soc: Starting SoC (0-1)
    - final_soc: Ending SoC (0-1)
    - temperature: Operating temperature in Celsius
    - resistance: Internal resistance in Ohms
    - sampling_rate: Data sampling frequency in Hz
    - soh: State of Health (0-1)
    - add_noise: Whether to add realistic measurement noise
    """
    # generate_multi_cycle_dataset
    # Calculate discharge time
    capacity_to_discharge = (initial_soc - final_soc) * nominal_capacity * soh
    discharge_current = C_rate * nominal_capacity  # Amperes
    discharge_time = capacity_to_discharge / discharge_current * 3600  # seconds
    
    # Time array
    num_samples = int(discharge_time * sampling_rate)
    time_s = np.linspace(0, discharge_time, num_samples)
    
    # Current profile (negative for discharge, with small variations)
    current_base = -discharge_current
    if add_noise:
        current_variation = 0.02 * discharge_current * np.sin(0.01 * time_s)
        current_noise = 0.01 * discharge_current * np.random.randn(num_samples)
        current_A = current_base + current_variation + current_noise
    else:
        current_A = np.ones(num_samples) * current_base
    
    # SoC calculation via Coulomb counting (physics-based)
    dt = np.diff(time_s, prepend=0)
    soc_change = np.cumsum(current_A * dt) / (3600 * nominal_capacity)
    SoC = initial_soc + soc_change
    SoC = np.clip(SoC, 0.0, 1.0)
    
    # Voltage calculation (OCV - IR drop)
    V_ocv = generate_ocv_curve(SoC)
    V_terminal = V_ocv - current_A * resistance
    
    if add_noise:
        voltage_noise = 0.005 * np.random.randn(num_samples)
        V_terminal += voltage_noise
    
    V_terminal = np.clip(V_terminal, 2.5, 4.3)
    
    # Temperature (with heat generation during discharge)
    if add_noise:
        temp_rise = 2.0 * (1 - SoC)  # Temperature rises as battery discharges
        temp_variation = 0.5 * np.sin(0.005 * time_s)
        temp_noise = 0.2 * np.random.randn(num_samples)
        temperature_C = temperature + temp_rise + temp_variation + temp_noise
    else:
        temperature_C = np.ones(num_samples) * temperature
    
    # Capacity (cumulative delivered)
    capacity_Ah = np.cumsum(np.abs(current_A) * dt) / 3600
    
    # State of Health (constant within cycle)
    SoH = np.ones(num_samples) * soh
    
    # State of Power (decreases with SoC)
    # Based on available power: P = V²/(4R)
    P_available = (V_terminal ** 2) / (4 * resistance)
    P_nominal = (3.7 ** 2) / (4 * resistance)  # Nominal at 3.7V
    SoP = P_available / P_nominal
    SoP = np.clip(SoP, 0.1, 1.0)
    
    # Create DataFrame
    df = pd.DataFrame({
        'cycle': cycle_number,
        'time_s': time_s,
        'current_A': current_A,
        'voltage_V': V_terminal,
        'temperature_C': temperature_C,
        'capacity_Ah': capacity_Ah,
        'SoC_CC': SoC,
        'SoH': SoH,
        'SoP': SoP,
        'V_ocv': V_ocv
    })
    
    return df

def generate_multi_cycle_dataset(
    num_cycles=10,
    C_rates=None,
    nominal_capacity=1.86,
    initial_soh=0.95,
    soh_degradation_per_cycle=0.01,
    temperatures=None,
    sampling_rate=1.0,
    add_noise=True
):
    """
    Generate multiple discharge cycles with aging
    
    Parameters:
    - num_cycles: Number of discharge cycles to generate
    - C_rates: List of C-rates for each cycle (random if None)
    - nominal_capacity: Battery nominal capacity in Ah
    - initial_soh: Starting State of Health
    - soh_degradation_per_cycle: SoH decrease per cycle
    - temperatures: List of temperatures for each cycle
    - sampling_rate: Data sampling frequency in Hz
    - add_noise: Whether to add realistic noise
    """
    
    all_cycles = []
    current_soh = initial_soh
    
    # Generate C-rates if not provided
    if C_rates is None:
        C_rates = np.random.choice([0.5, 1.0, 1.5, 2.0], size=num_cycles)
    
    # Generate temperatures if not provided
    if temperatures is None:
        temperatures = np.random.uniform(20, 35, size=num_cycles)
    
    print(f"Generating {num_cycles} discharge cycles...")
    
    for i in range(num_cycles):
        cycle_num = i + 1
        c_rate = C_rates[i] if i < len(C_rates) else 1.0
        temp = temperatures[i] if i < len(temperatures) else 25.0
        
        # Vary discharge depth slightly
        initial_soc = np.random.uniform(0.98, 1.0)
        final_soc = np.random.uniform(0.10, 0.20)
        
        # Resistance increases with degradation
        resistance = 0.08 * (1 + 0.5 * (1 - current_soh))
        
        print(f"  Cycle {cycle_num}: C-rate={c_rate:.1f}C, Temp={temp:.1f}°C, SoH={current_soh:.3f}")
        
        # Generate cycle
        cycle_df = generate_discharge_cycle(
            cycle_number=cycle_num,
            C_rate=c_rate,
            nominal_capacity=nominal_capacity,
            initial_soc=initial_soc,
            final_soc=final_soc,
            temperature=temp,
            resistance=resistance,
            sampling_rate=sampling_rate,
            soh=current_soh,
            add_noise=add_noise
        )
        
        all_cycles.append(cycle_df)
        
        # Degrade SoH for next cycle
        current_soh = max(0.7, current_soh - soh_degradation_per_cycle)
    
    # Combine all cycles
    full_dataset = pd.concat(all_cycles, ignore_index=True)
    
    print(f"\nGenerated {len(full_dataset)} total samples")
    print(f"SoC range: {full_dataset['SoC_CC'].min():.3f} - {full_dataset['SoC_CC'].max():.3f}")
    print(f"SoH range: {full_dataset['SoH'].min():.3f} - {full_dataset['SoH'].max():.3f}")
    print(f"Voltage range: {full_dataset['voltage_V'].min():.3f} - {full_dataset['voltage_V'].max():.3f} V")
    print(f"Current range: {full_dataset['current_A'].min():.3f} - {full_dataset['current_A'].max():.3f} A")
    
    return full_dataset

def visualize_synthetic_data(df, save_path='synthetic_data_preview.png'):
    """Visualize the generated synthetic data"""
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    
    # Plot 1: SoC vs Time (all cycles)
    for cycle in df['cycle'].unique():
        cycle_data = df[df['cycle'] == cycle]
        axes[0, 0].plot(cycle_data['time_s'], cycle_data['SoC_CC'], alpha=0.7, linewidth=2)
    axes[0, 0].set_title('State of Charge (All Cycles)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('SoC')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Voltage vs SoC
    axes[0, 1].scatter(df['SoC_CC'], df['voltage_V'], alpha=0.3, s=1)
    axes[0, 1].set_title('Voltage vs SoC Relationship', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('SoC')
    axes[0, 1].set_ylabel('Voltage (V)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Current profiles
    for cycle in df['cycle'].unique()[:5]:  # First 5 cycles only
        cycle_data = df[df['cycle'] == cycle]
        axes[1, 0].plot(cycle_data['time_s'], cycle_data['current_A'], alpha=0.7, linewidth=1.5, label=f'Cycle {cycle}')
    axes[1, 0].set_title('Current Profiles (First 5 Cycles)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Current (A)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: SoH evolution
    cycle_soh = df.groupby('cycle')['SoH'].first()
    axes[1, 1].plot(cycle_soh.index, cycle_soh.values, 'o-', linewidth=2, markersize=8, color='green')
    axes[1, 1].set_title('State of Health Evolution', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Cycle Number')
    axes[1, 1].set_ylabel('SoH')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 5: SoP vs SoC
    axes[2, 0].scatter(df['SoC_CC'], df['SoP'], alpha=0.3, s=1, color='orange')
    axes[2, 0].set_title('State of Power vs SoC', fontsize=12, fontweight='bold')
    axes[2, 0].set_xlabel('SoC')
    axes[2, 0].set_ylabel('SoP')
    axes[2, 0].grid(True, alpha=0.3)
    
    # Plot 6: Temperature profiles
    for cycle in df['cycle'].unique()[:5]:
        cycle_data = df[df['cycle'] == cycle]
        axes[2, 1].plot(cycle_data['time_s'], cycle_data['temperature_C'], alpha=0.7, linewidth=1.5)
    axes[2, 1].set_title('Temperature Profiles (First 5 Cycles)', fontsize=12, fontweight='bold')
    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].set_ylabel('Temperature (°C)')
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved as '{save_path}'")
    plt.show()

def validate_data_physics(df):
    """Validate that the synthetic data follows proper physics"""
    print("\n" + "="*60)
    print("DATA VALIDATION")
    print("="*60)
    
    issues = []
    
    # Check SoC decreases during discharge
    for cycle in df['cycle'].unique():
        cycle_data = df[df['cycle'] == cycle].sort_values('time_s')
        soc_trend = np.polyfit(range(len(cycle_data)), cycle_data['SoC_CC'], 1)[0]
        if soc_trend > 0:
            issues.append(f"Cycle {cycle}: SoC increasing (should decrease)")
    
    # Check current is negative (discharge)
    positive_current_pct = (df['current_A'] > 0).mean() * 100
    if positive_current_pct > 5:
        issues.append(f"{positive_current_pct:.1f}% samples have positive current")
    
    # Check voltage-SoC correlation
    correlation = np.corrcoef(df['SoC_CC'], df['voltage_V'])[0, 1]
    if correlation < 0.7:
        issues.append(f"Weak voltage-SoC correlation: {correlation:.3f}")
    
    # Check SoP-SoC correlation
    sop_soc_corr = np.corrcoef(df['SoC_CC'], df['SoP'])[0, 1]
    if sop_soc_corr < 0.5:
        issues.append(f"Weak SoP-SoC correlation: {sop_soc_corr:.3f}")
    
    if issues:
        print("⚠️  Validation issues found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✅ All physics validation checks passed!")
        print(f"  - SoC decreases during discharge")
        print(f"  - Current consistently negative (discharge)")
        print(f"  - Strong voltage-SoC correlation: {correlation:.3f}")
        print(f"  - Good SoP-SoC correlation: {sop_soc_corr:.3f}")
    
    print("="*60)

if __name__ == "__main__":
    print("="*60)
    print("SYNTHETIC BATTERY DATA GENERATOR")
    print("="*60)
    
    # Configuration
    config = {
        'num_cycles': 15,
        'C_rates': [0.5, 1.0, 1.5, 2.0, 1.0, 0.5, 1.5, 2.0, 1.0, 0.5, 1.0, 1.5, 1.0, 2.0, 1.0],
        'nominal_capacity': 1.86,
        'initial_soh': 0.95,
        'soh_degradation_per_cycle': 0.003,
        'temperatures': [25, 25, 30, 30, 25, 20, 25, 35, 30, 25, 20, 25, 30, 35, 25],
        'sampling_rate': 1.0,
        'add_noise': True
    }
    
    # Generate dataset
    df = generate_multi_cycle_dataset(**config)
    
    # Validate physics
    validate_data_physics(df)
    
    # Save to CSV
    output_file = 'synthetic_battery_discharge.csv'
    df.to_csv(output_file, index=False)
    print(f"\n✅ Data saved to '{output_file}'")
    
    # Show sample
    print("\nSample of generated data:")
    print(df.head(15).to_string(index=False))
    
    # Visualize
    visualize_synthetic_data(df)
    
    print("\n" + "="*60)
    print("DATA GENERATION COMPLETE")
    print("="*60)
    print(f"Ready for PINN training!")
    print(f"Use '{output_file}' as input to your training script")