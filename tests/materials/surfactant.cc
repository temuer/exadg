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

#include <deal.II/base/exceptions.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <exadg/structure/material/library/surfactant.h>

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace ExaDG::Structure;

namespace
{
using Model  = WiechertSurfactantModel<3, double>;
using scalar = Model::scalar;
using vector = Model::vector;
using tensor = Model::tensor;

double const time_step_size = 0.1;

// Without desorption (k_2 = 0), the kinetics are in equilibrium at Gamma* (relative concentration
// 1), so the history starts at the boundary between the regimes, which the regime checks use.
// make_desorbing_data() has the equilibrium below Gamma*.
WiechertSurfactantData
make_data()
{
  WiechertSurfactantData data;
  data.boundary_ids               = {7, 9};
  data.equilibrium_time           = 1.0;
  data.m_1                        = 48.0;
  data.m_2                        = 20.0;
  data.k_1                        = 2.0;
  data.k_2                        = 0.0;
  data.c                          = 0.5;
  data.relative_concentration_max = 2.0;
  data.gamma_ref                  = 70.0;
  data.gamma_eq                   = 22.0;
  data.gamma_min                  = 2.0;
  return data;
}

// k_1 c = k_2 = 1: equilibrium relative concentration 1 / 2, surface tension 70 - 48 / 2 = 46
WiechertSurfactantData
make_desorbing_data()
{
  WiechertSurfactantData data = make_data();
  data.k_2                    = 1.0;
  return data;
}

Model
make_initialized_model(WiechertSurfactantData const & data, double const surface_area = 1.0)
{
  Model model(data, 1);
  model.update(dealii::make_vectorized_array<double>(surface_area),
               data.equilibrium_time,
               time_step_size,
               0);
  return model;
}

tensor
zero_gradient()
{
  return tensor{};
}

vector
first_material_normal()
{
  vector result{};
  result[0] = 1.0;
  return result;
}

vector
negative_first_material_normal()
{
  vector result{};
  result[0] = -1.0;
  return result;
}

void
check_close(double const value,
            double const reference,
            double const tolerance,
            char const * message)
{
  if(std::abs(value - reference) > tolerance)
  {
    std::ostringstream output;
    output << message << " (value=" << value << ", reference=" << reference
           << ", tolerance=" << tolerance << ")";
    throw std::runtime_error(output.str());
  }
}

void
check_identity_surface_tensor(Model &      model,
                              double const surface_area,
                              double const expected_gamma,
                              double const time,
                              char const * message)
{
  tensor const P = model.surface_tension_1PK(zero_gradient(),
                                             first_material_normal(),
                                             dealii::make_vectorized_array<double>(surface_area),
                                             time,
                                             time_step_size,
                                             0);

  check_close(P[0][0][0], 0.0, 1.0e-12, message);
  check_close(P[1][1][0], expected_gamma, 1.0e-12, message);
  check_close(P[2][2][0], expected_gamma, 1.0e-12, message);
  check_close(P[0][1][0], 0.0, 1.0e-12, message);
  check_close(P[1][0][0], 0.0, 1.0e-12, message);
}

// surface tension of the time step to the area surface_area (zero displacement gradient)
double
gamma_at(Model const & model, double const surface_area, double const time)
{
  return model.surface_tension_1PK(zero_gradient(),
                                   first_material_normal(),
                                   dealii::make_vectorized_array<double>(surface_area),
                                   time,
                                   time_step_size,
                                   0)[1][1][0];
}

void
check_boundary_ids()
{
  WiechertSurfactantData data = make_data();

  Model model(data, 1);

  Assert(model.is_surfactant_boundary(7),
         dealii::ExcMessage("registered boundary was not detected"));
  Assert(model.is_surfactant_boundary(9),
         dealii::ExcMessage("second registered boundary was not detected"));
  Assert(not model.is_surfactant_boundary(8),
         dealii::ExcMessage("unregistered boundary was detected"));
}

void
check_equilibration()
{
  WiechertSurfactantData data = make_data();
  Model                  model(data, 1);
  model.update(dealii::make_vectorized_array<double>(1.0),
               data.equilibrium_time,
               time_step_size,
               0);

  check_identity_surface_tensor(model, 1.0, 0.0, 0.0, "initial equilibration stress is wrong");

  check_identity_surface_tensor(
    model, 1.0, 11.0, 0.5, "equilibration stress is not linearly ramped");

  check_identity_surface_tensor(
    model, 1.0, 22.0, data.equilibrium_time, "equilibrium stress is wrong");
}

void
check_regimes()
{
  WiechertSurfactantData data = make_data();

  {
    Model model = make_initialized_model(data);
    check_identity_surface_tensor(model, 0.8, 22.0 - 20.0 * 0.25, 1.1, "regime 2 stress is wrong");
  }

  {
    Model model = make_initialized_model(data);
    check_identity_surface_tensor(model, 0.4, 2.0, 1.1, "regime 3 stress is wrong");
  }
}

// With desorption, the history starts at the equilibrium of the kinetics below Gamma*, and the
// surface tension is ramped to its value there.
void
check_equilibrium_start()
{
  WiechertSurfactantData data = make_desorbing_data();

  {
    Model model = make_initialized_model(data);
    check_identity_surface_tensor(model, 1.0, 23.0, 0.5, "ramp to the equilibrium is wrong");
    check_identity_surface_tensor(
      model, 1.0, 46.0, data.equilibrium_time, "equilibrium surface tension is wrong");

    // at constant area, the equilibrium is kept
    for(unsigned int step = 1; step <= 5; ++step)
      model.update(dealii::make_vectorized_array<double>(1.0),
                   data.equilibrium_time + step * time_step_size,
                   time_step_size,
                   0);
    check_identity_surface_tensor(model, 1.0, 46.0, 1.6, "equilibrium is not kept");
  }

  {
    // after an expansion, at constant area, the concentration relaxes exactly exponentially:
    // Gamma_new - 1 / 2 = (Gamma_old - 1 / 2) exp(-(k_1 c + k_2) dt)
    Model        model         = make_initialized_model(data);
    double const concentration = (70.0 - gamma_at(model, 2.0, 1.1)) / 48.0;
    model.update(dealii::make_vectorized_array<double>(2.0), 1.1, time_step_size, 0);
    double const concentration_relaxed = (70.0 - gamma_at(model, 2.0, 1.2)) / 48.0;
    check_close(concentration_relaxed - 0.5,
                (concentration - 0.5) * std::exp(-2.0 * time_step_size),
                1.0e-14,
                "Langmuir relaxation at constant area is not exact");
  }

  {
    // a small compression stays below Gamma* and relaxes back to the equilibrium
    Model model = make_initialized_model(data);
    for(unsigned int step = 1; step <= 200; ++step)
      model.update(dealii::make_vectorized_array<double>(0.9),
                   data.equilibrium_time + step * time_step_size,
                   time_step_size,
                   0);
    check_identity_surface_tensor(model, 0.9, 46.0, 21.1, "relaxation to the equilibrium is wrong");
  }
}

// The time step is exact for an area linear in time: one time step gives the same concentration
// as 64 time steps along the same area. history: areas of the converged time steps before.
void
check_step_exactness(WiechertSurfactantData const & data,
                     std::vector<double> const &    history,
                     double const                   area_new,
                     char const *                   message)
{
  Model  one      = make_initialized_model(data);
  Model  many     = make_initialized_model(data);
  double time     = data.equilibrium_time;
  double area_old = 1.0;
  for(double const area : history)
  {
    time += time_step_size;
    one.update(dealii::make_vectorized_array<double>(area), time, time_step_size, 0);
    many.update(dealii::make_vectorized_array<double>(area), time, time_step_size, 0);
    area_old = area;
  }

  unsigned int const n = 64;
  for(unsigned int k = 1; k <= n; ++k)
    many.update(dealii::make_vectorized_array<double>(area_old + (area_new - area_old) * k / n),
                time + time_step_size * k / n,
                time_step_size / n,
                0);
  time += time_step_size;
  one.update(dealii::make_vectorized_array<double>(area_new), time, time_step_size, 0);

  // the same concentration gives the same surface tension one more time step later
  check_close(gamma_at(one, area_new, time + time_step_size),
              gamma_at(many, area_new, time + time_step_size),
              1.0e-11,
              message);
}

void
check_step_exactness()
{
  WiechertSurfactantData const desorbing = make_desorbing_data();
  // from the equilibrium Gamma = 1 / 2: Langmuir kinetics for the whole time step (A)
  check_step_exactness(desorbing, {}, 2.0, "expansion in the Langmuir regime is not exact");
  check_step_exactness(desorbing, {}, 0.8, "compression in the Langmuir regime is not exact");
  // compression through Gamma* within the time step (B), then insoluble (C) and squeeze-out
  check_step_exactness(desorbing, {}, 0.4, "compression through Gamma* is not exact");
  check_step_exactness(desorbing, {0.4}, 0.3, "insoluble compression is not exact");
  check_step_exactness(desorbing, {0.4}, 0.2, "squeeze-out is not exact");
  // expansion of the insoluble film through Gamma* within the time step (D)
  check_step_exactness(desorbing, {0.4}, 1.0, "expansion through Gamma* is not exact");

  // without desorption, from Gamma* (A to D)
  WiechertSurfactantData const data = make_data();
  check_step_exactness(data, {}, 1.2, "expansion from Gamma* is not exact");
  check_step_exactness(data, {4.0}, 0.8, "compression to Gamma* is not exact");
}

void
check_surface_area_derivatives()
{
  WiechertSurfactantData data  = make_data();
  Model                  model = make_initialized_model(data);

  model.update(dealii::make_vectorized_array<double>(4.0), 1.1, time_step_size, 0);

  double const surface_area = 4.0;
  double const delta_area   = 1.0e-3;
  double const epsilon      = 1.0e-6;
  double const expected_du_gamma =
    (gamma_at(model, surface_area + epsilon, 1.2) - gamma_at(model, surface_area - epsilon, 1.2)) /
    (2.0 * epsilon);

  tensor const zero_increment{};
  tensor const tangent = model.surface_tension_1PK_displacement_derivative(
    zero_increment,
    zero_gradient(),
    first_material_normal(),
    dealii::make_vectorized_array<double>(surface_area),
    dealii::make_vectorized_array<double>(delta_area),
    1.2,
    time_step_size,
    0);

  check_close(tangent[1][1][0],
              expected_du_gamma * delta_area,
              1.0e-10,
              "regime 1 surface-area derivative is wrong");

  Model        regime_2_model   = make_initialized_model(data);
  tensor const regime_2_tangent = regime_2_model.surface_tension_1PK_displacement_derivative(
    zero_increment,
    zero_gradient(),
    first_material_normal(),
    dealii::make_vectorized_array<double>(0.8),
    dealii::make_vectorized_array<double>(delta_area),
    1.2,
    time_step_size,
    0);
  double const expected_regime_2_du_gamma = data.m_2 / (0.8 * 0.8);
  check_close(regime_2_tangent[1][1][0],
              expected_regime_2_du_gamma * delta_area,
              1.0e-11,
              "regime 2 surface-area derivative is wrong");

  Model        regime_3_model   = make_initialized_model(data);
  tensor const regime_3_tangent = regime_3_model.surface_tension_1PK_displacement_derivative(
    zero_increment,
    zero_gradient(),
    first_material_normal(),
    dealii::make_vectorized_array<double>(0.4),
    dealii::make_vectorized_array<double>(delta_area),
    1.2,
    time_step_size,
    0);
  check_close(regime_3_tangent[1][1][0],
              0.0,
              1.0e-12,
              "regime 3 surface-area derivative is not zero");
}

void
check_surface_geometry()
{
  WiechertSurfactantData data  = make_data();
  Model                  model = make_initialized_model(data);

  tensor displacement_gradient{};
  for(std::size_t v = 0; v < scalar::size(); ++v)
    displacement_gradient[1][1][v] = 0.2;

  tensor const P = model.surface_tension_1PK(displacement_gradient,
                                             first_material_normal(),
                                             dealii::make_vectorized_array<double>(1.2),
                                             0.5,
                                             time_step_size,
                                             0);
  check_close(P[1][1][0], 11.0, 1.0e-12, "tangential surface geometry is wrong");
  check_close(P[2][2][0], 13.2, 1.0e-12, "surface-area stretch is wrong");

  tensor const P_reversed = model.surface_tension_1PK(displacement_gradient,
                                                      negative_first_material_normal(),
                                                      dealii::make_vectorized_array<double>(1.2),
                                                      0.5,
                                                      time_step_size,
                                                      0);
  for(unsigned int i = 0; i < 3; ++i)
    for(unsigned int j = 0; j < 3; ++j)
      check_close(P_reversed[i][j][0],
                  P[i][j][0],
                  1.0e-12,
                  "surface tensor depends on normal orientation");
}

// history_area > 0: one more converged time step to this area at time 1.1 before the check
void
check_full_tangent(WiechertSurfactantData const & data,
                   double const                   surface_area,
                   double const                   time,
                   double const                   history_area = 0.0)
{
  Model model = make_initialized_model(data);
  if(history_area > 0.0)
    model.update(dealii::make_vectorized_array<double>(history_area), 1.1, time_step_size, 0);

  tensor increment{};
  for(std::size_t v = 0; v < scalar::size(); ++v)
    increment[1][1][v] = 0.03;

  scalar const area_increment = dealii::make_vectorized_array<double>(surface_area * 0.03);
  tensor const analytical =
    model.surface_tension_1PK_displacement_derivative(increment,
                                                      zero_gradient(),
                                                      first_material_normal(),
                                                      dealii::make_vectorized_array<double>(
                                                        surface_area),
                                                      area_increment,
                                                      time,
                                                      time_step_size,
                                                      0);

  double const epsilon        = 1.0e-7;
  tensor       gradient_plus  = zero_gradient();
  tensor       gradient_minus = zero_gradient();
  gradient_plus[1][1] += epsilon * increment[1][1];
  gradient_minus[1][1] -= epsilon * increment[1][1];

  tensor const P_plus  = model.surface_tension_1PK(gradient_plus,
                                                  first_material_normal(),
                                                  dealii::make_vectorized_array<double>(
                                                    surface_area * (1.0 + epsilon * 0.03)),
                                                  time,
                                                  time_step_size,
                                                  0);
  tensor const P_minus = model.surface_tension_1PK(gradient_minus,
                                                   first_material_normal(),
                                                   dealii::make_vectorized_array<double>(
                                                     surface_area * (1.0 - epsilon * 0.03)),
                                                   time,
                                                   time_step_size,
                                                   0);

  check_close((P_plus[1][1][0] - P_minus[1][1][0]) / (2.0 * epsilon),
              analytical[1][1][0],
              1.0e-7,
              "full surfactant tangent is wrong");
}

void
check_vectorized_lanes()
{
  WiechertSurfactantData data  = make_data();
  Model                  model = make_initialized_model(data);

  scalar surface_area = dealii::make_vectorized_array<double>(1.0);
  for(std::size_t v = 0; v < scalar::size(); ++v)
    surface_area[v] = (v % 2 == 0) ? 0.8 : 0.4;

  tensor const P = model.surface_tension_1PK(
    zero_gradient(), first_material_normal(), surface_area, 1.1, time_step_size, 0);

  for(std::size_t v = 0; v < scalar::size(); ++v)
  {
    double const expected = (v % 2 == 0) ? 17.0 : 2.0;
    check_close(P[1][1][v], expected, 1.0e-12, "vectorized lane result is wrong");
  }
}
} // namespace

int
main()
{
  try
  {
    check_boundary_ids();
    check_equilibration();
    check_regimes();
    check_equilibrium_start();
    check_surface_area_derivatives();
    check_surface_geometry();
    check_step_exactness();
    check_full_tangent(make_data(), 0.8, 1.1);
    check_full_tangent(make_data(), 0.4, 1.1);
    // time steps crossing Gamma* = 1: from the insoluble film (Gamma_old = 1) by expansion to
    // Gamma_new < 1, and from Langmuir kinetics (Gamma_old < 1) by compression to Gamma_new > 1
    check_full_tangent(make_data(), 1.2, 1.1);
    check_full_tangent(make_data(), 0.8, 1.2, 4.0);
    // with desorption: Langmuir kinetics for the whole time step, compression through Gamma*,
    // insoluble compression, and expansion of the insoluble film through Gamma*
    check_full_tangent(make_desorbing_data(), 2.0, 1.1);
    check_full_tangent(make_desorbing_data(), 0.8, 1.1);
    check_full_tangent(make_desorbing_data(), 0.4, 1.1);
    check_full_tangent(make_desorbing_data(), 0.3, 1.2, 0.4);
    check_full_tangent(make_desorbing_data(), 1.0, 1.2, 0.4);
    check_vectorized_lanes();

    std::cout << "Surfactant checks: PASS" << std::endl;
    return 0;
  }
  catch(std::exception const & exception)
  {
    std::cerr << "Surfactant checks: FAIL\n" << exception.what() << std::endl;
    return 1;
  }
}
