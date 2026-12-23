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

#ifndef STRUCTURE_MATERIAL_LIBRARY_SURFACTANT
#define STRUCTURE_MATERIAL_LIBRARY_SURFACTANT

#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>
#include <deal.II/base/vectorization.h>

#include <array>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Structure
{

template<int dim, typename Number>
class SurfactantInterface
{
public:
  using scalar           = dealii::VectorizedArray<Number>;
  using vector           = dealii::Tensor<1, dim, scalar>;
  using tensor           = dealii::Tensor<2, dim, scalar>;
  using symmetric_tensor = dealii::SymmetricTensor<2, dim, scalar>;

  virtual ~SurfactantInterface() = default;

  virtual tensor
  surface_tension_1PK(tensor const &     displacement_gradient,
                      vector const &     material_normal_vector,
                      scalar const &     surface_area_new,
                      double const       time,
                      double const       time_step_size,
                      unsigned int const face) const = 0;

  virtual tensor
  surface_tension_1PK_displacement_derivative(tensor const &     displacement_gradient_increment,
                                              tensor const &     displacement_gradient,
                                              vector const &     material_normal_vector,
                                              scalar const &     surface_area_new,
                                              scalar const &     surface_area_new_increment,
                                              double const       time,
                                              double const       time_step_size,
                                              unsigned int const face) const = 0;

  /**
   * Positive semi-definite part of surface_tension_1PK_displacement_derivative() for
   * preconditioners, see the implementation.
   */
  virtual tensor
  surface_tension_1PK_displacement_derivative_positive_part(
    tensor const &     displacement_gradient_increment,
    tensor const &     displacement_gradient,
    vector const &     material_normal_vector,
    scalar const &     surface_area_new,
    scalar const &     surface_area_new_increment,
    double const       time,
    double const       time_step_size,
    unsigned int const face) const = 0;

  virtual void
  update(scalar const &     surface_area_new,
         double const       time,
         double const       time_step_size,
         unsigned int const boundary_face_id) = 0;

  virtual bool
  is_surfactant_boundary(dealii::types::boundary_id boundary_id) const = 0;
};

/*
 * Surfactant model of Otis et al. (1994) in the form of Wiechert et al. (2009). The relative
 * concentration is Gamma / Gamma*, where Gamma* is the maximum equilibrium concentration, which the
 * film reaches only for c -> infinity. Below Gamma*, Langmuir kinetics with the equilibrium
 * k_1 c / (k_1 c + k_2) (< 1 if k_2 > 0); between Gamma* and the maximum, an insoluble film; at
 * the maximum, squeeze-out.
 *
 * During [0, equilibrium_time], the surface tension is ramped linearly to its value at the
 * equilibrium of the kinetics; afterwards the kinetics start from that equilibrium. Each time step
 * is integrated exactly for a surface area that is linear in time over the time step, including
 * the switch between the regimes within the time step (advance_relative_concentration() in
 * surfactant.cpp). The time steps should therefore not straddle kinks of the load path.
 */
struct WiechertSurfactantData
{
  std::unordered_set<dealii::types::boundary_id> boundary_ids{};
  double equilibrium_time{std::numeric_limits<double>::quiet_NaN()};
  double m_1{std::numeric_limits<double>::quiet_NaN()};
  double m_2{std::numeric_limits<double>::quiet_NaN()};
  double k_1{std::numeric_limits<double>::quiet_NaN()};
  double k_2{std::numeric_limits<double>::quiet_NaN()};
  double c{std::numeric_limits<double>::quiet_NaN()};
  double relative_concentration_max{std::numeric_limits<double>::quiet_NaN()};
  double gamma_ref{std::numeric_limits<double>::quiet_NaN()};
  // gamma* of Otis et al.: the surface tension at Gamma* (relative concentration 1), where the two
  // isotherms meet. It is not the surface tension at the equilibrium of the kinetics, which is
  // gamma_ref - m_1 k_1 c / (k_1 c + k_2) and higher if k_2 > 0.
  double gamma_eq{std::numeric_limits<double>::quiet_NaN()};
  double gamma_min{std::numeric_limits<double>::quiet_NaN()};

  // If true (default), the consistent follower-load tangent of the surfactant
  // surface tension (dP_surf/d(displacement)) is assembled. If false, this tangent
  // is omitted and the surfactant is treated as a dead load in the Jacobian; the
  // surface tension is still applied through the residual, but the global tangent
  // stays symmetric positive definite (useful when the multigrid smoother cannot
  // handle the indefinite geometric-stiffness contribution).
  bool consistent_tangent{true};
};

template<int dim, typename Number>
class WiechertSurfactantModel : public SurfactantInterface<dim, Number>
{
public:
  using scalar           = typename SurfactantInterface<dim, Number>::scalar;
  using vector           = typename SurfactantInterface<dim, Number>::vector;
  using tensor           = typename SurfactantInterface<dim, Number>::tensor;
  using symmetric_tensor = typename SurfactantInterface<dim, Number>::symmetric_tensor;

  WiechertSurfactantModel(WiechertSurfactantData const & data,
                          unsigned int                   n_boundary_face_batches);

  tensor
  surface_tension_1PK(tensor const &     displacement_gradient,
                      vector const &     material_normal_vector,
                      scalar const &     surface_area_new,
                      double const       time,
                      double const       time_step_size,
                      unsigned int const face) const override;

  tensor
  surface_tension_1PK_displacement_derivative(tensor const &     displacement_gradient_increment,
                                              tensor const &     displacement_gradient,
                                              vector const &     material_normal_vector,
                                              scalar const &     surface_area_new,
                                              scalar const &     surface_area_new_increment,
                                              double const       time,
                                              double const       time_step_size,
                                              unsigned int const face) const override;

  tensor
  surface_tension_1PK_displacement_derivative_positive_part(
    tensor const &     displacement_gradient_increment,
    tensor const &     displacement_gradient,
    vector const &     material_normal_vector,
    scalar const &     surface_area_new,
    scalar const &     surface_area_new_increment,
    double const       time,
    double const       time_step_size,
    unsigned int const face) const override;

  void
  update(scalar const &     surface_area_new,
         double const       time,
         double const       time_step_size,
         unsigned int const boundary_face_id) override;

  bool
  is_surfactant_boundary(dealii::types::boundary_id boundary_id) const override;

private:
  std::pair<scalar, std::array<unsigned int, scalar::size()>>
  surface_tension_and_current_regime(scalar const &     surface_area_new,
                                     double const       delta_t,
                                     unsigned int const face) const;

  scalar
  surface_tension_displacement_derivative(scalar const & surface_area_new,
                                          scalar const & surface_area_new_increment,
                                          std::array<unsigned int, scalar::size()> const & regime,
                                          double const       time_step_size,
                                          unsigned int const face_id) const;

  WiechertSurfactantData const & data;

  struct SurfactantHistory
  {
    scalar relative_concentration;
    scalar surface_area;
  };

  std::vector<SurfactantHistory> history_variables_old;
};

} // namespace Structure

} // namespace ExaDG

#endif /* STRUCTURE_MATERIAL_LIBRARY_SURFACTANT */