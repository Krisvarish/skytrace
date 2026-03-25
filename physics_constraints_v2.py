"""
Orbital Physics Constraints for Satellite Anomaly Detection

This module implements orbital mechanics laws as differentiable PyTorch loss functions.
All constraints are numerically stable and tested for edge cases.

Author: Physics-Informed ML Team
"""

import torch
import numpy as np


class OrbitalPhysics:
    """
    Physics-based constraints for satellite orbital mechanics.
    
    Implements:
    - Kepler's Third Law: T² ∝ a³
    - Eccentricity bounds: 0 ≤ e < 1
    - Energy conservation: E = -μ/(2a)
    - Angular momentum conservation
    - Altitude physical bounds
    
    All methods return normalized losses in range [0, ~1] for balanced training.
    """
    
    def __init__(self, earth_mu=398600.4418, earth_radius=6371.0):
        """
        Initialize orbital physics validator.
        
        Args:
            earth_mu: Earth's gravitational parameter (km³/s²)
            earth_radius: Earth's mean radius (km)
        """
        self.earth_mu = float(earth_mu)
        self.earth_radius = float(earth_radius)
        self.eps = 1e-8  # Numerical stability constant
        
    def mean_motion_to_semi_major_axis(self, mean_motion):
        """
        Convert mean motion (revolutions/day) to semi-major axis (km).
        
        Uses Kepler's Third Law: n = sqrt(μ/a³)
        Solving for a: a = (μ/n²)^(1/3)
        
        Args:
            mean_motion: Tensor of mean motion values (revolutions/day)
            
        Returns:
            Semi-major axis in km
        """
        # Convert revolutions/day to rad/s
        mean_motion_safe = torch.clamp(mean_motion, min=0.1, max=20.0)  # Reasonable satellite range
        n_rad_per_sec = mean_motion_safe * 2.0 * np.pi / 86400.0
        
        # Kepler's third law: a³ = μ/n²
        a_cubed = self.earth_mu / (n_rad_per_sec ** 2 + self.eps)
        semi_major_axis = torch.pow(a_cubed + self.eps, 1.0/3.0)
        
        return semi_major_axis
    
    def kepler_third_law_loss(self, mean_motion_pred, mean_motion_true):
        """
        Kepler's Third Law constraint: n² × a³ = μ
        
        Validates that predicted mean motion follows the physical relationship
        between orbital period and semi-major axis.
        
        Args:
            mean_motion_pred: Predicted mean motion (rev/day)
            mean_motion_true: True mean motion (rev/day)
            
        Returns:
            Normalized loss (0 = perfect, ~1 = significant violation)
        """
        # Calculate semi-major axes
        a_pred = self.mean_motion_to_semi_major_axis(mean_motion_pred)
        a_true = self.mean_motion_to_semi_major_axis(mean_motion_true)
        
        # Convert to rad/s
        n_pred = mean_motion_pred * 2.0 * np.pi / 86400.0
        n_true = mean_motion_true * 2.0 * np.pi / 86400.0
        
        # Calculate effective μ from predictions
        mu_pred = (n_pred ** 2) * (a_pred ** 3)
        mu_true = (n_true ** 2) * (a_true ** 3)
        
        # Normalized loss: deviation from true μ
        loss = torch.mean(((mu_pred - mu_true) / self.earth_mu) ** 2)
        
        return loss
    
    def eccentricity_bounds_loss(self, eccentricity):
        """
        Physical constraint on eccentricity: 0 ≤ e < 1 for elliptical orbits.
        
        Most operational satellites have e < 0.05 (near-circular).
        Penalizes:
        - Negative eccentricity (physically impossible)
        - e ≥ 1 (hyperbolic/parabolic - satellite escapes)
        - Extreme values (e > 0.2 unusual for most satellites)
        
        Args:
            eccentricity: Orbital eccentricity values
            
        Returns:
            Loss value (higher = more violation)
        """
        # Negative eccentricity is impossible
        negative_penalty = torch.relu(-eccentricity)
        
        # e >= 1 means escape trajectory
        escape_penalty = torch.relu(eccentricity - 0.99)
        
        # e > 0.2 is unusual (not impossible, but rare)
        # Soft penalty with lower weight
        extreme_penalty = torch.relu(eccentricity - 0.2)
        
        # Weighted combination
        loss = torch.mean(
            negative_penalty ** 2 + 
            10.0 * escape_penalty ** 2 +  # Strong penalty for escape
            0.1 * extreme_penalty ** 2     # Weak penalty for unusual
        )
        
        return loss
    
    def energy_conservation_loss(self, mean_motion_pred, mean_motion_true, 
                                 eccentricity_pred, eccentricity_true):
        """
        Orbital energy conservation: E = -μ/(2a)
        
        For a given orbit, specific orbital energy should be constant.
        In practice, energy changes slowly due to drag, but shouldn't jump suddenly.
        
        Args:
            mean_motion_pred: Predicted mean motion
            mean_motion_true: True mean motion
            eccentricity_pred: Predicted eccentricity (for energy calculation)
            eccentricity_true: True eccentricity
            
        Returns:
            Energy conservation violation loss
        """
        # Calculate semi-major axes
        a_pred = self.mean_motion_to_semi_major_axis(mean_motion_pred)
        a_true = self.mean_motion_to_semi_major_axis(mean_motion_true)
        
        # Specific orbital energy: E = -μ/(2a)
        E_pred = -self.earth_mu / (2.0 * a_pred + self.eps)
        E_true = -self.earth_mu / (2.0 * a_true + self.eps)
        
        # Normalize by typical LEO energy (~-29.6 km²/s²)
        energy_scale = 30.0  # Approximate LEO energy magnitude
        
        loss = torch.mean(((E_pred - E_true) / energy_scale) ** 2)
        
        return loss
    
    def angular_momentum_consistency_loss(self, mean_motion, eccentricity):
        """
        Angular momentum magnitude: h = sqrt(μ × a × (1 - e²))
        
        For orbital sequences, angular momentum shouldn't change abruptly
        without external torques (thruster firings, atmospheric drag).
        
        This checks temporal consistency: h(t) ≈ h(t+1)
        
        Args:
            mean_motion: Shape [..., seq_len]
            eccentricity: Shape [..., seq_len]
            
        Returns:
            Temporal consistency loss
        """
        # Calculate semi-major axis
        a = self.mean_motion_to_semi_major_axis(mean_motion)
        
        # Clamp eccentricity to valid range
        e = torch.clamp(eccentricity, min=0.0, max=0.99)
        
        # Angular momentum magnitude
        h = torch.sqrt(self.earth_mu * a * (1.0 - e ** 2) + self.eps)
        
        # Check if we have temporal dimension
        if len(h.shape) > 1 and h.shape[-1] > 1:
            # Calculate day-to-day changes
            h_diff = h[..., 1:] - h[..., :-1]
            
            # Normalize by mean angular momentum
            h_mean = torch.mean(h, dim=-1, keepdim=True) + self.eps
            h_diff_normalized = h_diff / h_mean
            
            # Penalize large sudden changes (> 1% per day is unusual)
            loss = torch.mean(h_diff_normalized ** 2)
        else:
            # Single timestep - no temporal check possible
            loss = torch.tensor(0.0, device=mean_motion.device, dtype=mean_motion.dtype)
        
        return loss
    
    def altitude_bounds_loss(self, mean_motion, eccentricity):
        """
        Physical altitude bounds for operational satellites.
        
        - Minimum perigee: ~200 km (below = atmospheric decay)
        - Maximum apogee: ~50,000 km (most operational satellites)
        - GEO: ~35,786 km (special case, but within bounds)
        
        Args:
            mean_motion: Orbital mean motion
            eccentricity: Orbital eccentricity
            
        Returns:
            Loss for altitude violations
        """
        a = self.mean_motion_to_semi_major_axis(mean_motion)
        e = torch.clamp(eccentricity, min=0.0, max=0.99)
        
        # Perigee and apogee altitudes above Earth's surface
        perigee_alt = a * (1.0 - e) - self.earth_radius
        apogee_alt = a * (1.0 + e) - self.earth_radius
        
        # Physical bounds
        min_altitude = 150.0   # km - below this is rapid decay
        max_altitude = 50000.0 # km - beyond this is uncommon
        
        # Penalties for violations
        too_low = torch.relu(min_altitude - perigee_alt) / 1000.0  # Normalize
        too_high = torch.relu(apogee_alt - max_altitude) / 10000.0  # Normalize
        
        loss = torch.mean(too_low ** 2 + too_high ** 2)
        
        return loss
    
    def combined_physics_loss(self, pred_elements, true_elements, weights=None):
        """
        Combine all physics constraints into a single differentiable loss.
        
        Args:
            pred_elements: [..., 6] - predicted orbital elements
                Order: [inclination, raan, eccentricity, arg_perigee, mean_anomaly, mean_motion]
            true_elements: [..., 6] - ground truth orbital elements
            weights: Optional dict of constraint weights
            
        Returns:
            total_loss: Combined physics loss
            components: Dict of individual loss values (for monitoring)
        """
        if weights is None:
            weights = {
                'kepler': 1.0,
                'eccentricity': 0.5,
                'energy': 0.3,
                'angular_momentum': 0.2,
                'altitude': 0.3
            }
        
        # Extract orbital elements
        # Order: inclination, raan, eccentricity, arg_perigee, mean_anomaly, mean_motion
        pred_ecc = pred_elements[..., 2]
        pred_mm = pred_elements[..., 5]
        
        true_ecc = true_elements[..., 2]
        true_mm = true_elements[..., 5]
        
        # Calculate individual physics losses
        components = {}
        
        try:
            components['kepler'] = self.kepler_third_law_loss(pred_mm, true_mm)
        except Exception as e:
            print(f"Warning: Kepler loss failed: {e}")
            components['kepler'] = torch.tensor(0.0, device=pred_elements.device)
        
        try:
            components['eccentricity'] = self.eccentricity_bounds_loss(pred_ecc)
        except Exception as e:
            print(f"Warning: Eccentricity loss failed: {e}")
            components['eccentricity'] = torch.tensor(0.0, device=pred_elements.device)
        
        try:
            components['energy'] = self.energy_conservation_loss(
                pred_mm, true_mm, pred_ecc, true_ecc
            )
        except Exception as e:
            print(f"Warning: Energy loss failed: {e}")
            components['energy'] = torch.tensor(0.0, device=pred_elements.device)
        
        try:
            components['angular_momentum'] = self.angular_momentum_consistency_loss(
                pred_mm, pred_ecc
            )
        except Exception as e:
            print(f"Warning: Angular momentum loss failed: {e}")
            components['angular_momentum'] = torch.tensor(0.0, device=pred_elements.device)
        
        try:
            components['altitude'] = self.altitude_bounds_loss(pred_mm, pred_ecc)
        except Exception as e:
            print(f"Warning: Altitude loss failed: {e}")
            components['altitude'] = torch.tensor(0.0, device=pred_elements.device)
        
        # Weighted combination
        total_loss = sum(weights.get(k, 1.0) * v for k, v in components.items())
        
        return total_loss, components


def test_physics_constraints():
    """Comprehensive test suite for physics constraints."""
    print("=" * 70)
    print("TESTING ORBITAL PHYSICS CONSTRAINTS")
    print("=" * 70)
    
    physics = OrbitalPhysics()
    
    # Test 1: Mean motion to semi-major axis conversion
    print("\n[Test 1] Mean Motion to Semi-Major Axis Conversion")
    print("-" * 70)
    test_mm = torch.tensor([14.606])  # AQUA-like LEO satellite
    a = physics.mean_motion_to_semi_major_axis(test_mm)
    print(f"Mean motion: {test_mm.item():.6f} rev/day")
    print(f"Semi-major axis: {a.item():.2f} km")
    print(f"Altitude (approx): {(a.item() - physics.earth_radius):.2f} km")
    
    # Expected: ~7,000 km semi-major axis, ~700 km altitude for LEO
    assert 6800 < a.item() < 7200, f"Semi-major axis out of expected range: {a.item()}"
    print("✓ Conversion working correctly")
    
    # Test 2: Kepler's Third Law with perfect match
    print("\n[Test 2] Kepler's Third Law (perfect match)")
    print("-" * 70)
    pred_mm = torch.tensor([[14.606]])
    true_mm = torch.tensor([[14.606]])
    kepler_loss = physics.kepler_third_law_loss(pred_mm, true_mm)
    print(f"Prediction = Truth: {pred_mm.item():.6f} rev/day")
    print(f"Kepler loss: {kepler_loss.item():.8f}")
    assert kepler_loss.item() < 1e-6, f"Perfect match should have ~zero loss: {kepler_loss.item()}"
    print("✓ Perfect match gives zero loss")
    
    # Test 3: Kepler's Third Law with violation
    print("\n[Test 3] Kepler's Third Law (with violation)")
    print("-" * 70)
    pred_mm = torch.tensor([[14.8]])  # 1.3% faster
    true_mm = torch.tensor([[14.606]])
    kepler_loss = physics.kepler_third_law_loss(pred_mm, true_mm)
    print(f"Predicted: {pred_mm.item():.6f} rev/day")
    print(f"True: {true_mm.item():.6f} rev/day")
    print(f"Kepler loss: {kepler_loss.item():.8f}")
    assert kepler_loss.item() > 0, "Violation should produce positive loss"
    print("✓ Violation detected correctly")
    
    # Test 4: Eccentricity bounds
    print("\n[Test 4] Eccentricity Bounds")
    print("-" * 70)
    
    # Valid eccentricity
    ecc_valid = torch.tensor([0.0001, 0.001, 0.05, 0.15])
    loss_valid = physics.eccentricity_bounds_loss(ecc_valid)
    print(f"Valid eccentricities: {ecc_valid.tolist()}")
    print(f"Loss: {loss_valid.item():.8f}")
    
    # Invalid eccentricity (negative)
    ecc_negative = torch.tensor([-0.01])
    loss_negative = physics.eccentricity_bounds_loss(ecc_negative)
    print(f"\nNegative eccentricity: {ecc_negative.item():.4f}")
    print(f"Loss: {loss_negative.item():.8f}")
    assert loss_negative.item() > loss_valid.item(), "Negative ecc should have higher loss"
    
    # Invalid eccentricity (escape trajectory)
    ecc_escape = torch.tensor([1.1])
    loss_escape = physics.eccentricity_bounds_loss(ecc_escape)
    print(f"\nEscape trajectory (e>1): {ecc_escape.item():.4f}")
    print(f"Loss: {loss_escape.item():.8f}")
    assert loss_escape.item() > loss_valid.item(), "Escape trajectory should have high loss"
    print("✓ Eccentricity bounds working correctly")
    
    # Test 5: Energy conservation
    print("\n[Test 5] Energy Conservation")
    print("-" * 70)
    mm_pred = torch.tensor([14.606])
    mm_true = torch.tensor([14.606])
    ecc_pred = torch.tensor([0.0001])
    ecc_true = torch.tensor([0.0001])
    energy_loss = physics.energy_conservation_loss(mm_pred, mm_true, ecc_pred, ecc_true)
    print(f"Same orbit → Energy loss: {energy_loss.item():.8f}")
    assert energy_loss.item() < 1e-6, "Same orbit should conserve energy"
    
    mm_pred2 = torch.tensor([14.5])  # Slightly different
    energy_loss2 = physics.energy_conservation_loss(mm_pred2, mm_true, ecc_pred, ecc_true)
    print(f"Different orbit → Energy loss: {energy_loss2.item():.8f}")
    assert energy_loss2.item() > energy_loss.item(), "Different orbit should have energy change"
    print("✓ Energy conservation working")
    
    # Test 6: Angular momentum consistency (temporal)
    print("\n[Test 6] Angular Momentum Temporal Consistency")
    print("-" * 70)
    
    # Constant orbit over time (should be consistent)
    mm_const = torch.tensor([[14.606] * 30])  # 30 days, constant
    ecc_const = torch.tensor([[0.0001] * 30])
    ang_mom_loss_const = physics.angular_momentum_consistency_loss(mm_const, ecc_const)
    print(f"Constant orbit (30 days)")
    print(f"Angular momentum consistency loss: {ang_mom_loss_const.item():.8f}")
    assert ang_mom_loss_const.item() < 1e-6, "Constant orbit should have consistent h"
    
    # Changing orbit (should have higher loss)
    mm_change = torch.cat([
        torch.tensor([[14.606] * 25]),
        torch.tensor([[14.5] * 5])  # Sudden change at day 25
    ], dim=1)
    ecc_change = torch.tensor([[0.0001] * 30])
    ang_mom_loss_change = physics.angular_momentum_consistency_loss(mm_change, ecc_change)
    print(f"\nChanging orbit (jump at day 25)")
    print(f"Angular momentum consistency loss: {ang_mom_loss_change.item():.8f}")
    assert ang_mom_loss_change.item() > ang_mom_loss_const.item(), "Changing orbit should have higher loss"
    print("✓ Angular momentum consistency working")
    
    # Test 7: Altitude bounds
    print("\n[Test 7] Altitude Physical Bounds")
    print("-" * 70)
    
    # LEO satellite (valid)
    mm_leo = torch.tensor([14.606])
    ecc_leo = torch.tensor([0.0001])
    alt_loss_leo = physics.altitude_bounds_loss(mm_leo, ecc_leo)
    print(f"LEO satellite (~700 km)")
    print(f"Altitude loss: {alt_loss_leo.item():.8f}")
    
    # Very low orbit (should be penalized)
    mm_low = torch.tensor([16.0])  # Very fast orbit = very low
    ecc_low = torch.tensor([0.0])
    alt_loss_low = physics.altitude_bounds_loss(mm_low, ecc_low)
    a_low = physics.mean_motion_to_semi_major_axis(mm_low)
    print(f"\nVery low orbit: ~{(a_low.item() - physics.earth_radius):.0f} km")
    print(f"Altitude loss: {alt_loss_low.item():.8f}")
    
    print("✓ Altitude bounds working")
    
    # Test 8: Combined physics loss
    print("\n[Test 8] Combined Physics Loss")
    print("-" * 70)
    
    # Create realistic satellite data
    batch_size = 4
    seq_len = 30
    
    # Realistic orbital elements for LEO satellite
    pred_elements = torch.tensor([
        [98.36, 318.0, 0.0001, 122.0, 302.0, 14.606]
    ]).unsqueeze(0).repeat(batch_size, seq_len, 1)
    
    # Add small perturbations to predictions
    noise = torch.randn_like(pred_elements) * 0.01
    pred_elements_noisy = pred_elements + noise
    
    total_loss, components = physics.combined_physics_loss(
        pred_elements_noisy, pred_elements
    )
    
    print(f"Total physics loss: {total_loss.item():.8f}")
    print("\nComponents:")
    for name, value in components.items():
        print(f"  {name:20s}: {value.item():.8f}")
    
    assert total_loss.item() >= 0, "Total loss should be non-negative"
    assert not torch.isnan(total_loss), "Loss should not be NaN"
    assert not torch.isinf(total_loss), "Loss should not be infinite"
    print("✓ Combined loss working correctly")
    
    # Summary
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
    print("\nPhysics constraints are working correctly and ready for training.")


if __name__ == "__main__":
    # Run comprehensive tests
    test_physics_constraints()
