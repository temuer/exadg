/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#include <deal.II/base/exception_macros.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/physics/elasticity/kinematics.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>
#include <algorithm>
#include <cmath>
#include <limits>


#include <exadg/structure/material/library/surfactant.h>

namespace ExaDG
{
namespace Structure
{

namespace
{
// The time integrator accumulates the time step by step, while the equilibrium time comes from the
// input with finitely many digits. Both differ by far less than a time step, so compare them with a
// tolerance of a small fraction of the time step. Without it, the history reset at the equilibrium
// time can be skipped and the kinetics start one time step early.
double
equilibrium_time_tolerance(double const time_step_size)
{
  return 1.0e-6 * time_step_size;
}

bool
before_equilibrium_time(double const time,
                        double const time_step_size,
                        double const equilibrium_time)
{
  return time < equilibrium_time - equilibrium_time_tolerance(time_step_size);
}

bool
at_or_before_equilibrium_time(double const time,
                              double const time_step_size,
                              double const equilibrium_time)
{
  return time <= equilibrium_time + equilibrium_time_tolerance(time_step_size);
}

template<typename Number>
void
assert_finite(dealii::VectorizedArray<Number> const & value)
{
  for(std::size_t v{0}; v < dealii::VectorizedArray<Number>::size(); ++v)
    AssertIsFinite(value[v]);
}

template<typename Number>
void
assert_finite_nonnegative(Number const & value, char const * const name)
{
  AssertIsFinite(value);
  Assert(value >= 0.0, dealii::ExcMessage(name));
}

template<typename Number>
void
assert_finite_nonnegative(dealii::VectorizedArray<Number> const & value, char const * const name)
{
  for(std::size_t v{0}; v < dealii::VectorizedArray<Number>::size(); ++v)
    assert_finite_nonnegative(value[v], name);
}

template<typename Number>
void
assert_finite_positive(Number const & value, char const * const name)
{
  AssertIsFinite(value);
  Assert(value > 0.0, dealii::ExcMessage(name));
}

template<typename Number>
void
assert_finite_positive(dealii::VectorizedArray<Number> const & value, char const * const name)
{
  for(std::size_t v{0}; v < dealii::VectorizedArray<Number>::size(); ++v)
    assert_finite_positive(value[v], name);
}

template<typename Number>
void
assert_valid_concentration(Number const &     value,
                           double const       concentration_max,
                           char const * const name)
{
  AssertIsFinite(value);
  Assert(value >= 0.0 && value <= concentration_max, dealii::ExcMessage(name));
}

template<typename Number>
void
assert_valid_concentration(dealii::VectorizedArray<Number> const & value,
                           double const                            concentration_max,
                           char const * const                      name)
{
  for(std::size_t v{0}; v < dealii::VectorizedArray<Number>::size(); ++v)
    assert_valid_concentration(value[v], concentration_max, name);
}

bool
approximately_equal(double const a, double const b)
{
  double const scale = std::max(std::abs(a), std::abs(b));
  return std::abs(a - b) <= 1.0e-12 + 1.0e-10 * scale;
}

// Equilibrium of the Langmuir kinetics at constant surface area (Otis et al. 1994, Eq. 2),
// relative to the maximum equilibrium concentration Gamma*: k_1 c / (k_1 c + k_2). It is below 1
// whenever surfactant desorbs (k_2 > 0), as Gamma* is only reached for c -> infinity. Without any
// exchange with the bulk (k_1 c = k_2 = 0), every concentration is an equilibrium and Gamma* is
// used.
double
equilibrium_relative_concentration(WiechertSurfactantData const & data)
{
  double const adsorption = data.k_1 * data.c;
  double const rate       = adsorption + data.k_2;
  return rate > 0.0 ? adsorption / rate : 1.0;
}

// Surface tension at equilibrium_relative_concentration(): the first isotherm below Gamma*, and
// gamma_eq (gamma*) at Gamma* itself, where the two isotherms meet.
double
equilibrium_surface_tension(WiechertSurfactantData const & data)
{
  double const concentration = equilibrium_relative_concentration(data);
  return concentration < 1.0 ? data.gamma_ref - data.m_1 * concentration : data.gamma_eq;
}

// Surface tension during the equilibration [0, equilibrium_time]: a linear ramp to the equilibrium
// surface tension, at which the kinetics start.
double
ramped_surface_tension(WiechertSurfactantData const & data, double const time)
{
  return equilibrium_surface_tension(data) * time / data.equilibrium_time;
}

// phi(r) = int_0^r exp(-lambda (r - u)) du and psi(r) = int_0^r exp(-lambda (r - u)) u du of
// advance_relative_concentration(), by their series for small lambda r (also lambda = 0)
std::array<double, 2>
langmuir_weights(double const lambda, double const r)
{
  double const x = lambda * r;
  if(x < 1.0e-4)
    return {{r * (1.0 - x / 2.0 + x * x / 6.0), r * r * (0.5 - x / 6.0 + x * x / 24.0)}};

  double const phi = -std::expm1(-x) / lambda;
  return {{phi, (r - phi) / lambda}};
}

struct ConcentrationUpdate
{
  double value;      // relative concentration at the end of the time step
  double derivative; // its derivative with respect to the new surface area
};

/*
 * One time step of the kinetics of one face: from the relative concentration Gamma_old at the
 * surface area S_old to the surface area S_new, with the area assumed linear in time over the time
 * step, S(t) = S_old + sigma t, sigma = (S_new - S_old) / dt. For such an area the step is exact.
 * With the amount M = Gamma S, a = k_1 c and lambda = k_1 c + k_2:
 *
 *  - Langmuir kinetics (Gamma < 1): dM/dt = a S - lambda M, so that after the time r from M_0, S_0
 *      M(r) = exp(-lambda r) M_0 + a (S_0 phi(r) + sigma psi(r)), see langmuir_weights();
 *  - insoluble film (Gamma >= 1): M is constant, and Gamma is at most Gamma_max (squeeze-out).
 *
 * The step switches between the two at the time t* in the time step where Gamma crosses 1:
 *  A: Gamma_old < 1 and Langmuir kinetics for the whole time step;
 *  B: Gamma_old < 1 and Gamma reaches 1 at t* (only under compression), insoluble afterwards;
 *  C: Gamma_old >= 1 and insoluble for the whole time step;
 *  D: Gamma_old >= 1 and Gamma drops to 1 at t* (only under expansion), Langmuir afterwards.
 *
 * Choosing the kinetics once per time step from Gamma_old instead (backward Euler, as before)
 * misses the switch within the time step: at the time step sizes of the alveolar campaign, the
 * periodic hysteresis loops were off by up to 50 percent, without monotone convergence.
 */
ConcentrationUpdate
advance_relative_concentration(WiechertSurfactantData const & data,
                               double const                   concentration_old,
                               double const                   area_old,
                               double const                   area_new,
                               double const                   time_step_size)
{
  double const a      = data.k_1 * data.c;
  double const lambda = a + data.k_2;
  double const h      = time_step_size;
  double const sigma  = (area_new - area_old) / h;
  double const M_old  = concentration_old * area_old;

  // amount M and psi after the time r of Langmuir kinetics from the amount M_0 at the area S_0
  auto const langmuir = [&](double const M_0, double const S_0, double const r)
  {
    std::array<double, 2> const weights = langmuir_weights(lambda, r);
    return std::array<double, 2>{
      {std::exp(-lambda * r) * M_0 + a * (S_0 * weights[0] + sigma * weights[1]), weights[1]}};
  };

  // insoluble film at the end of the time step with the amount M and dM / dS_new
  auto const insoluble = [&](double const M, double const dM_dS_new)
  {
    double const value = M / area_new;
    if(value >= data.relative_concentration_max)
      return ConcentrationUpdate{data.relative_concentration_max, 0.0}; // squeeze-out
    return ConcentrationUpdate{value, (dM_dS_new - value) / area_new};
  };

  if(concentration_old < 1.0)
  {
    std::array<double, 2> const end = langmuir(M_old, area_old, h);
    if(end[0] < area_new) // A
    {
      double const value = end[0] / area_new;
      return {value, (a * end[1] / h - value) / area_new};
    }

    // B: root t* of g(t) = M(t) - S(t) in [0, h], with g(0) < 0 <= g(h). g'' has the sign of
    // curvature, so that Newton's method started at h (g convex) or at 0 (g concave) converges
    // monotonically.
    double const curvature =
      lambda > 0.0 ? M_old - a * area_old / lambda + a * sigma / (lambda * lambda) : 0.0;
    double t = curvature >= 0.0 ? h : 0.0;
    for(unsigned int iteration = 0;; ++iteration)
    {
      double const S = area_old + sigma * t;
      double const M = langmuir(M_old, area_old, t)[0];
      double const g = M - S;
      if(std::abs(g) <= 32.0 * std::numeric_limits<double>::epsilon() * S)
        break;
      Assert(iteration < 20, dealii::ExcMessage("surfactant crossing time does not converge"));
      if(iteration >= 20)
        break;
      t = std::clamp(t - g / (a * S - lambda * M - sigma), 0.0, h);
    }

    double const area_crossing = area_old + sigma * t;
    double const psi_crossing  = langmuir(M_old, area_old, t)[1];
    // dt* / dsigma from g(t*, sigma) = 0, where dg/dt = -(k_2 S + sigma) > 0
    double const dt_dsigma = (a * psi_crossing - t) / (data.k_2 * area_crossing + sigma);
    return insoluble(area_crossing, (t + sigma * dt_dsigma) / h);
  }

  if(sigma <= 0.0 or M_old >= area_new) // C
    return insoluble(M_old, 0.0);

  // D: S(t*) = M_old, Langmuir kinetics from the amount M_old at the area M_old for h - t*
  double const                t_crossing = (M_old - area_old) / sigma;
  std::array<double, 2> const end        = langmuir(M_old, M_old, h - t_crossing);
  double const                value      = end[0] / area_new;
  double const dM_dS_new = ((a * area_new - lambda * end[0]) * t_crossing / sigma + a * end[1]) / h;
  return {value, (dM_dS_new - value) / area_new};
}
} // namespace

template<int dim, typename Number>
WiechertSurfactantModel<dim, Number>::WiechertSurfactantModel(WiechertSurfactantData const & data,
                                                              unsigned int n_boundary_face_batches)
  : data(data),
    history_variables_old(n_boundary_face_batches,
                          SurfactantHistory{dealii::make_vectorized_array<Number>(
                                              std::numeric_limits<Number>::quiet_NaN()),
                                            dealii::make_vectorized_array<Number>(
                                              std::numeric_limits<Number>::quiet_NaN())})
{
  assert_finite_positive(data.equilibrium_time, "equilibrium_time must be finite and positive");
  assert_finite_nonnegative(data.m_1, "m_1 must be finite and nonnegative");
  assert_finite_positive(data.m_2, "m_2 must be finite and positive");
  assert_finite_nonnegative(data.k_1, "k_1 must be finite and nonnegative");
  assert_finite_nonnegative(data.k_2, "k_2 must be finite and nonnegative");
  assert_finite_nonnegative(data.c, "bulk concentration must be finite and nonnegative");
  assert_finite_positive(data.relative_concentration_max - 1.0,
                         "relative concentration maximum must be finite and greater than one");
  assert_finite_nonnegative(data.gamma_ref,
                            "reference surface tension must be finite and nonnegative");
  assert_finite_nonnegative(data.gamma_eq,
                            "equilibrium surface tension must be finite and nonnegative");
  assert_finite_nonnegative(data.gamma_min,
                            "minimum surface tension must be finite and nonnegative");

  Assert(data.gamma_ref >= data.gamma_eq,
         dealii::ExcMessage("surfactant surface tensions must satisfy gamma_ref >= gamma_eq"));
  Assert(data.gamma_eq >= data.gamma_min,
         dealii::ExcMessage("surfactant surface tensions must satisfy gamma_eq >= gamma_min"));

  Assert(approximately_equal(data.m_1, data.gamma_ref - data.gamma_eq),
         dealii::ExcMessage("surfactant m_1 is inconsistent with the first isotherm"));
  Assert(approximately_equal(data.gamma_min,
                             data.gamma_eq - data.m_2 * (data.relative_concentration_max - 1.0)),
         dealii::ExcMessage("surfactant regime two isotherm is inconsistent with gamma_min"));
}

template<int dim, typename Number>
bool
WiechertSurfactantModel<dim, Number>::is_surfactant_boundary(
  dealii::types::boundary_id boundary_id) const
{
  return data.boundary_ids.find(boundary_id) != data.boundary_ids.end();
}

template<int dim, typename Number>
auto
WiechertSurfactantModel<dim, Number>::surface_tension_1PK(tensor const &     displacement_gradient,
                                                          vector const &     material_normal_vector,
                                                          scalar const &     surface_area_new,
                                                          double const       time,
                                                          double const       time_step_size,
                                                          unsigned int const face) const -> tensor
{
  assert_finite_nonnegative(time, "time must be finite and nonnegative");
  assert_finite_positive(time_step_size, "time step size must be finite and positive");
  assert_finite_positive(surface_area_new, "surface area must be finite and positive");

  //! UNTIL EQUIILIBRIUM TIME IS ACHIEVED, GRADUALLY APPLY EQUILIBRIUM SURFACE TENSION
  auto const [gamma, regime] =
    before_equilibrium_time(time, time_step_size, data.equilibrium_time) ?
      std::pair<scalar, std::array<unsigned int, scalar::size()>>{
        dealii::make_vectorized_array<Number>(ramped_surface_tension(data, time)), {}} :
      surface_tension_and_current_regime(surface_area_new, time_step_size, face);

  // Regime is not needed further here.
  (void)regime;

  tensor const F = compute_F(displacement_gradient);
  scalar const J = dealii::determinant(F);
  assert_finite_positive(J, "deformation determinant must be finite and positive");

  tensor const F_inv       = dealii::invert(F);
  vector const n_star      = J * dealii::transpose(F_inv) * material_normal_vector;
  scalar const n_star_norm = n_star.norm();
  assert_finite_positive(n_star_norm, "length of normal must be finite and positive");

  vector const           n = n_star / n_star_norm;
  symmetric_tensor const n_projector =
    get_identity_symmetric_tensor<dim, Number>() - dealii::symmetrize(dealii::outer_product(n, n));

  return gamma * n_star_norm * n_projector * dealii::transpose(F_inv);
}

template<int dim, typename Number>
auto
WiechertSurfactantModel<dim, Number>::surface_tension_1PK_displacement_derivative(
  tensor const &     displacement_gradient_increment,
  tensor const &     displacement_gradient,
  vector const &     material_normal_vector,
  scalar const &     surface_area_new,
  scalar const &     surface_area_new_increment,
  double const       time,
  double const       time_step_size,
  unsigned int const face) const -> tensor
{
  assert_finite_nonnegative(time, "time must be finite and nonnegative");
  assert_finite_positive(time_step_size, "time step size must be finite and positive");
  assert_finite_positive(surface_area_new, "surface area must be finite and positive");
  assert_finite(surface_area_new_increment);

  // OMIT THE CONSISTENT (FOLLOWER-LOAD) TANGENT OF THE SURFACTANT SURFACE TENSION.
  // The derivative dP_surf/d(displacement) is a geometric stiffness that introduces
  // negative eigenvalues into the global tangent (it is indefinite on multigrid
  // levels), which the SPD Chebyshev/GMRES multigrid smoothers cannot handle. When
  // this flag is false we deliberately return a zero linearization: the surfactant
  // surface tension is then treated as a *dead load* in the Jacobian (its value is
  // still applied through the residual via surface_tension_1PK), so the global
  // tangent stays symmetric positive definite and the nonlinear solve remains
  // robust. The surface-tension dynamics (gamma responding to area changes) are
  // unaffected because they live in the residual, not in this derivative.
  if(!data.consistent_tangent)
    return tensor{};

  //! UNTIL EQUIILIBRIUM TIME IS ACHIEVED, GRADUALLY APPLY EQUILIBRIUM SURFACE TENSION
  // The surface tension has to be the same as in surface_tension_1PK(). During the ramp, it does
  // not depend on the surface area, i.e., Du_gamma = 0.
  bool const ramp = before_equilibrium_time(time, time_step_size, data.equilibrium_time);

  auto const [gamma, regime] =
    ramp ?
      std::pair<scalar, std::array<unsigned int, scalar::size()>>{
        dealii::make_vectorized_array<Number>(ramped_surface_tension(data, time)), {}} :
      surface_tension_and_current_regime(surface_area_new, time_step_size, face);

  scalar const Du_gamma = ramp ? 0.0 :
                                 surface_tension_displacement_derivative(surface_area_new,
                                                                         surface_area_new_increment,
                                                                         regime,
                                                                         time_step_size,
                                                                         face);

  tensor const F = dealii::Physics::Elasticity::Kinematics::F(displacement_gradient);
  scalar const J = dealii::determinant(F);
  assert_finite_positive(J, "surfactant deformation determinant must be finite and positive");
  tensor const F_inv       = dealii::invert(F);
  tensor const F_inv_T     = dealii::transpose(F_inv);
  vector const n_star      = J * material_normal_vector * F_inv;
  scalar const n_star_norm = n_star.norm();
  assert_finite_positive(n_star_norm, "surfactant transformed normal must be finite and nonzero");
  vector const           n = n_star / n_star_norm;
  symmetric_tensor const n_projector =
    get_identity_symmetric_tensor<dim, Number>() - dealii::symmetrize(dealii::outer_product(n, n));

  tensor const Du_F_inv = -F_inv * displacement_gradient_increment * F_inv;
  scalar const Du_J     = J * dealii::trace(displacement_gradient_increment * F_inv);

  vector const Du_n_star =
    Du_J * material_normal_vector * F_inv + J * material_normal_vector * Du_F_inv;
  scalar const Du_n_star_norm = n * Du_n_star;

  tensor Du_P_gamma{};

  // Du gamma term
  {
    Du_P_gamma += Du_gamma * n_star_norm * n_projector * F_inv_T;
  }

  // Du n_star_norm term
  {
    Du_P_gamma += gamma * Du_n_star_norm * n_projector * F_inv_T;
  }

  // Du n_projector term
  {
    vector           Du_n           = (1.0 / n_star_norm) * n_projector * Du_n_star;
    symmetric_tensor Du_n_projector = 2.0 * dealii::symmetrize(dealii::outer_product(n, Du_n));
    Du_P_gamma += -gamma * n_star_norm * Du_n_projector * F_inv_T;
  }

  // Du F_inv_T term
  {
    Du_P_gamma += gamma * n_star_norm * n_projector * dealii::transpose(Du_F_inv);
  }

  return Du_P_gamma;
}

/*
 * With the surface gradient G = Grad(d) F^{-1} (I - n x n) of an increment d, the second variation
 * of the surface energy per current area is
 *
 *   gamma ((tr G)^2 - G : G^T + |n . G|^2) + (increment of gamma) tr(G).
 *
 * The first two terms can be negative (they vanish for flat surfaces up to boundary terms). Only
 * the last two terms are considered here, i.e., the tension of the surface with respect to
 * out-of-plane displacements, and the elasticity of the surfactant, where gamma increases with the
 * surface area.
 */
template<int dim, typename Number>
auto
WiechertSurfactantModel<dim, Number>::surface_tension_1PK_displacement_derivative_positive_part(
  tensor const &     displacement_gradient_increment,
  tensor const &     displacement_gradient,
  vector const &     material_normal_vector,
  scalar const &     surface_area_new,
  scalar const &     surface_area_new_increment,
  double const       time,
  double const       time_step_size,
  unsigned int const face) const -> tensor
{
  // see surface_tension_1PK_displacement_derivative()
  if(not data.consistent_tangent)
    return tensor{};

  bool const ramp = before_equilibrium_time(time, time_step_size, data.equilibrium_time);

  auto const [gamma, regime] =
    ramp ?
      std::pair<scalar, std::array<unsigned int, scalar::size()>>{
        dealii::make_vectorized_array<Number>(ramped_surface_tension(data, time)), {}} :
      surface_tension_and_current_regime(surface_area_new, time_step_size, face);

  scalar const Du_gamma = ramp ? 0.0 :
                                 surface_tension_displacement_derivative(surface_area_new,
                                                                         surface_area_new_increment,
                                                                         regime,
                                                                         time_step_size,
                                                                         face);

  tensor const F           = dealii::Physics::Elasticity::Kinematics::F(displacement_gradient);
  tensor const F_inv       = dealii::invert(F);
  tensor const F_inv_T     = dealii::transpose(F_inv);
  vector const n_star      = dealii::determinant(F) * material_normal_vector * F_inv;
  scalar const n_star_norm = n_star.norm();
  vector const n           = n_star / n_star_norm;
  tensor const n_projector =
    get_identity_tensor<dim, Number>() - static_cast<tensor>(dealii::outer_product(n, n));

  // n . G
  vector const n_G = (n * displacement_gradient_increment * F_inv) * n_projector;

  return n_star_norm * (Du_gamma * n_projector * F_inv_T +
                        gamma * static_cast<tensor>(dealii::outer_product(n, n_G)) * F_inv_T);
}

template<int dim, typename Number>
auto
WiechertSurfactantModel<dim, Number>::surface_tension_and_current_regime(
  scalar const &     surface_area_new,
  double const       time_step_size,
  unsigned int const face) const -> std::pair<scalar, std::array<unsigned int, scalar::size()>>
{
  scalar gamma = dealii::make_vectorized_array<Number>(0.0);

  std::array<unsigned int, scalar::size()> regime{};

  scalar const & relative_concentration_old = history_variables_old[face].relative_concentration;
  scalar const & surface_area_old           = history_variables_old[face].surface_area;

  assert_valid_concentration(relative_concentration_old,
                             data.relative_concentration_max,
                             "surfactant concentration history is invalid or not initialized");
  assert_finite_positive(surface_area_old, "surface area history is not initialized");

  scalar relative_concentration_new = dealii::make_vectorized_array<Number>(0.0);

  for(std::size_t v{0}; v < scalar::size(); v++)
  {
    // relative concentration at the end of the time step, see advance_relative_concentration()
    relative_concentration_new[v] =
      static_cast<Number>(advance_relative_concentration(data,
                                                         relative_concentration_old[v],
                                                         surface_area_old[v],
                                                         surface_area_new[v],
                                                         time_step_size)
                            .value);

    AssertIsFinite(relative_concentration_new[v]);

    relative_concentration_new[v] =
      std::min(static_cast<Number>(data.relative_concentration_max), relative_concentration_new[v]);

    assert_valid_concentration(relative_concentration_new[v],
                               data.relative_concentration_max,
                               "surfactant concentration update is outside its valid range");

    // Determination of current generalized surface energy
    // gamma

    if(relative_concentration_new[v] < 1.0)
    {
      regime[v] = 1;
      gamma[v]  = data.gamma_ref - data.m_1 * relative_concentration_new[v];
    }
    else if(relative_concentration_new[v] < data.relative_concentration_max)
    {
      regime[v] = 2;
      gamma[v]  = data.gamma_eq - data.m_2 * (relative_concentration_new[v] - 1.0);
    }
    else
    {
      regime[v] = 3;
      gamma[v]  = data.gamma_min;
    }
  }

  return {gamma, regime};
}

template<int dim, typename Number>
auto
WiechertSurfactantModel<dim, Number>::surface_tension_displacement_derivative(
  scalar const &                                   surface_area_new,
  scalar const &                                   surface_area_new_increment,
  std::array<unsigned int, scalar::size()> const & regime,
  double const                                     time_step_size,
  unsigned int const                               face_id) const -> scalar
{
  scalar Du_gamma = dealii::make_vectorized_array<Number>(0.0);

  // d gamma / dS = d gamma / d Gamma_new * d Gamma_new / dS: the isotherm slope follows the regime
  // of Gamma_new, d Gamma_new / dS the time step of advance_relative_concentration(). Regime 3
  // means that the clamp to relative_concentration_max is active, where Gamma_new does not depend
  // on S.
  for(std::size_t v{0}; v < scalar::size(); v++)
  {
    if(regime[v] == 3)
      continue;

    Assert(regime[v] == 1 or regime[v] == 2, dealii::ExcMessage("invalid surfactant regime"));

    Number const relative_concentration_old =
      history_variables_old[face_id].relative_concentration[v];
    assert_valid_concentration(relative_concentration_old,
                               data.relative_concentration_max,
                               "surfactant concentration history is invalid");
    Number const surface_area_old = history_variables_old[face_id].surface_area[v];
    assert_finite_positive(surface_area_old, "surface area history is not initialized");

    Number const dGamma_dS = static_cast<Number>(
      advance_relative_concentration(
        data, relative_concentration_old, surface_area_old, surface_area_new[v], time_step_size)
        .derivative);

    // gamma decreases with Gamma in regimes 1 and 2
    Number const slope = static_cast<Number>(regime[v] == 1 ? data.m_1 : data.m_2);

    Du_gamma[v] = -slope * dGamma_dS * surface_area_new_increment[v];
  }

  return Du_gamma;
}

template<int dim, typename Number>
auto
WiechertSurfactantModel<dim, Number>::update(scalar const &     surface_area_new,
                                             double const       time,
                                             double const       time_step_size,
                                             unsigned int const boundary_face_id) -> void
{
  assert_finite_nonnegative(time, "time must be finite and nonnegative");
  assert_finite_positive(time_step_size, "time step size must be finite and positive");
  assert_finite_positive(surface_area_new, "surface area must be finite and positive");

  //! UNTIL EQUILIBRIUM TIME IS ACHIEVED
  // Until time is queal to equilibrium time, history variables are not used. For later use, set
  // them to the equilibrium state.
  if(at_or_before_equilibrium_time(time, time_step_size, data.equilibrium_time))
  {
    // Equilibrium of the kinetics at constant surface area (below Gamma* if surfactant desorbs)
    history_variables_old[boundary_face_id].relative_concentration =
      static_cast<Number>(equilibrium_relative_concentration(data));

    // Store actual surface area
    history_variables_old[boundary_face_id].surface_area = surface_area_new;

    return;
  }

  scalar const relative_concentration_old =
    history_variables_old[boundary_face_id].relative_concentration;
  scalar const surface_area_old = history_variables_old[boundary_face_id].surface_area;

  assert_valid_concentration(relative_concentration_old,
                             data.relative_concentration_max,
                             "surfactant concentration history is invalid or not initialized");
  assert_finite_positive(surface_area_old, "surface area history is not initialized");

  for(std::size_t v{0}; v < scalar::size(); v++)
  {
    // the same time step as in surface_tension_and_current_regime()
    Number const relative_concentration_new =
      static_cast<Number>(advance_relative_concentration(data,
                                                         relative_concentration_old[v],
                                                         surface_area_old[v],
                                                         surface_area_new[v],
                                                         time_step_size)
                            .value);

    // Update relative concentration (enforce range)
    AssertIsFinite(relative_concentration_new);

    history_variables_old[boundary_face_id].relative_concentration[v] =
      std::min(relative_concentration_new, static_cast<Number>(data.relative_concentration_max));

    history_variables_old[boundary_face_id].relative_concentration[v] =
      std::max(static_cast<Number>(0.0),
               history_variables_old[boundary_face_id].relative_concentration[v]);

    Assert(history_variables_old[boundary_face_id].relative_concentration[v] >= 0.0 &&
             history_variables_old[boundary_face_id].relative_concentration[v] <=
               data.relative_concentration_max,
           dealii::ExcMessage("surfactant concentration history is outside its valid range"));
  }

  // Update surface area
  history_variables_old[boundary_face_id].surface_area = surface_area_new;
}

template class WiechertSurfactantModel<2, double>;
template class WiechertSurfactantModel<3, double>;

template class WiechertSurfactantModel<2, float>;
template class WiechertSurfactantModel<3, float>;

} // namespace Structure

} // namespace ExaDG
