/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <exadg/structure/spatial_discretization/operators/boundary_conditions.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>
#include <exadg/structure/spatial_discretization/operators/nonlinear_operator.h>
#include "exadg/structure/material/library/alveolar_tissue.h"
#include "exadg/structure/material/library/surfactant.h"

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &   matrix_free,
  dealii::AffineConstraints<Number> const & affine_constraints,
  OperatorData<dim> const &                 data)
{
  Base::initialize(matrix_free, affine_constraints, data);

  set_macroscopic_displacement_gradient(dealii::Tensor<2, dim>());

  // set by the time integrator before each nonlinear solve
  time_step_size = 0.0;

  // integrator_lin always refers to evaluation in the reference configuration.
  integrator_lin = std::make_shared<IntegratorCell>(*this->matrix_free,
                                                    this->operator_data.dof_index_inhomogeneous,
                                                    this->operator_data.quad_index);
  face_integrator_lin =
    std::make_shared<IntegratorFace>(*this->matrix_free,
                                     this->operator_data.dof_index_inhomogeneous,
                                     this->operator_data.quad_index);

  // It should not make a difference here whether we use dof_index or dof_index_inhomogeneous.
  this->matrix_free->initialize_dof_vector(displacement_lin, this->operator_data.dof_index);
  displacement_lin.update_ghost_values();

  if(this->operator_data.spatial_integration)
  {
    // Deep copy of matrix_free to use different mappings.
    this->matrix_free_spatial.copy_from(*this->matrix_free);

    // Setup spatial mapping based on linearization vector and undeformed mapping,
    // where parameter check enforces mapping_degree == degree.
    this->mapping_spatial =
      std::make_shared<MappingDoFVector<dim, Number>>(this->operator_data.mapping_degree);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate_nonlinear(VectorType & dst, VectorType const & src) const
{
  AssertThrow(this->operator_data.pull_back_traction == false,
              dealii::ExcMessage("Neumann data expected in respective "
                                 "configuration for comparison."));

  if(this->operator_data.spatial_integration and (not this->operator_data.force_material_residual))
  {
    this->matrix_free_spatial.loop(&This::cell_loop_nonlinear,
                                   &This::face_loop_nonlinear,
                                   &This::boundary_face_loop_nonlinear,
                                   this,
                                   dst,
                                   src,
                                   true);
  }
  else
  {
    this->matrix_free->loop(&This::cell_loop_nonlinear,
                            &This::face_loop_nonlinear,
                            &This::boundary_face_loop_nonlinear,
                            this,
                            dst,
                            src,
                            true);
  }
}

template<int dim, typename Number>
bool
NonLinearOperator<dim, Number>::valid_deformation(VectorType const & displacement) const
{
  Number dst = 0.0;

  // dst has to remain zero for a valid deformation state
  this->matrix_free->cell_loop(&This::cell_loop_valid_deformation,
                               this,
                               dst,
                               displacement,
                               false /* no zeroing of dst vector */);

  // sum over all MPI processes
  Number valid = 0.0;
  valid        = dealii::Utilities::MPI::sum(
    dst, this->matrix_free->get_dof_handler(this->operator_data.dof_index).get_mpi_communicator());

  return (valid == 0.0);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_mapping_undeformed(
  std::shared_ptr<dealii::Mapping<dim> const> mapping) const
{
  this->mapping_undeformed = mapping;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_solution_linearization(
  VectorType const & vector,
  bool const         update_cell_data,
  bool const         update_mapping,
  bool const         update_matrix_if_necessary) const
{
  // Check for valid deformation state.
  bool const valid_deformation_field = valid_deformation(vector);
  if(not valid_deformation_field)
  {
    std::cout << "the linearization vector does not correspond to an invertible mapping on lvl "
              << this->get_level() << "  ## \n";
  }

  if(valid_deformation_field or this->operator_data.check_type != 1)
  {
    displacement_lin = vector;
    displacement_lin.update_ghost_values();

    // update cached linearization data
    if(update_cell_data)
    {
      this->set_cell_linearization_data(displacement_lin);
    }

    // update mapping to spatial configuration
    if(this->operator_data.spatial_integration and update_mapping)
    {
      this->mapping_spatial->initialize_mapping_from_dof_vector(
        this->mapping_undeformed, displacement_lin, this->matrix_free->get_dof_handler());
      this->matrix_free_spatial.update_mapping(*mapping_spatial->get_mapping());
    }

    if(update_matrix_if_necessary)
    {
      this->assemble_matrix_if_necessary();
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_update_materials(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  // With the current selection of materials, nothing is necessary here.
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::face_loop_update_materials(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  // With the current selection of materials, nothing is necessary here.
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;
}

template<int dim, typename Number>
auto
NonLinearOperator<dim, Number>::calculate_surface_area(IntegratorFace const & integrator) const
  -> scalar
{
  scalar surface_area = dealii::make_vectorized_array<Number>(0.0);

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    tensor const F = compute_F(get_displacement_gradient(integrator, q));
    vector const N = integrator.normal_vector(q);
    // da/dA * n = det F F^{-T} * N := n_star
    // -> da/dA = n_star.norm()
    vector const n_star      = determinant(F) * transpose(invert(F)) * N;
    scalar       n_star_norm = n_star.norm();

    scalar JxW = integrator.JxW(q);

    surface_area += n_star_norm * JxW;
  }

  return surface_area;
}

template<int dim, typename Number>
auto
NonLinearOperator<dim, Number>::calculate_surface_area_increment(
  IntegratorFace const & integrator_lin,
  IntegratorFace const & integrator) const -> scalar
{
  scalar surface_area_increment = dealii::make_vectorized_array<Number>(0.0);

  for(unsigned int q = 0; q < integrator_lin.n_q_points; ++q)
  {
    tensor const F       = compute_F(get_displacement_gradient(integrator_lin, q));
    vector const N       = integrator_lin.normal_vector(q);
    tensor       F_inv_T = transpose(invert(F));
    // da/dA * n = det F F^{-T} * N := n_star
    // -> da/dA = n_star.norm()
    vector const           n_star      = determinant(F) * F_inv_T * N;
    scalar                 n_star_norm = n_star.norm();
    vector const           n           = n_star / n_star_norm;
    symmetric_tensor const n_projector = get_identity_symmetric_tensor<dim, Number>() -
                                         dealii::symmetrize(dealii::outer_product(n, n));

    scalar JxW = integrator_lin.JxW(q);

    surface_area_increment +=
      n_star_norm * dealii::scalar_product(n_projector * F_inv_T, integrator.get_gradient(q)) * JxW;
  }

  return surface_area_increment;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::boundary_face_loop_update_materials(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)dst;

  auto alveolar_surfactant = dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
    this->material_handler.get_material().get());

  if(alveolar_surfactant == nullptr)
  {
    return;
  }

  IntegratorFace integrator_m_inhom(matrix_free,
                                    true,
                                    this->operator_data.dof_index_inhomogeneous,
                                    this->operator_data.quad_index);

  for(unsigned int face = range.first; face < range.second; face++)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);

    if(!alveolar_surfactant->get_surfactant_model().is_surfactant_boundary(boundary_id))
    {
      continue;
    }

    this->reinit_boundary_face(integrator_m_inhom, face);

    integrator_m_inhom.gather_evaluate(src, dealii::EvaluationFlags::gradients);

    scalar const surface_area = calculate_surface_area(integrator_m_inhom);

    alveolar_surfactant->get_surfactant_model().update(surface_area,
                                                       this->time,
                                                       this->time_step_size,
                                                       face);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::update_materials(
  VectorType const & last_displacement_solution) const
{
  VectorType dummy;
  this->matrix_free->loop(&This::cell_loop_update_materials,
                          &This::face_loop_update_materials,
                          &This::boundary_face_loop_update_materials,
                          this,
                          dummy,
                          last_displacement_solution);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_macroscopic_displacement_gradient(
  dealii::Tensor<2, dim> const & gradient) const
{
  // The spatial mapping is built from the displacement vector alone, i.e., it would miss H * X.
  AssertThrow(gradient.norm() == 0.0 or not this->operator_data.spatial_integration,
              dealii::ExcMessage("A macroscopic displacement gradient is not supported in "
                                 "combination with spatial_integration."));

  macroscopic_displacement_gradient = gradient;

  for(unsigned int i = 0; i < dim; ++i)
    for(unsigned int j = 0; j < dim; ++j)
      macroscopic_displacement_gradient_vectorized[i][j] =
        dealii::make_vectorized_array<Number>(static_cast<Number>(gradient[i][j]));
}

template<int dim, typename Number>
dealii::Tensor<2, dim> const &
NonLinearOperator<dim, Number>::get_macroscopic_displacement_gradient() const
{
  return macroscopic_displacement_gradient;
}

template<int dim, typename Number>
HomogenizationIntegrals<dim>
NonLinearOperator<dim, Number>::compute_homogenization_integrals(
  VectorType const &                           displacement,
  std::set<dealii::types::boundary_id> const & area_boundary_ids) const
{
  AssertThrow(not this->operator_data.spatial_integration,
              dealii::ExcMessage("Homogenization integrals are only implemented for integration "
                                 "in the reference configuration."));

  dealii::MatrixFree<dim, Number> const & matrix_free = *this->matrix_free;

  // ghost values are needed to evaluate locally owned cells
  VectorType src;
  matrix_free.initialize_dof_vector(src, this->operator_data.dof_index);
  src.copy_locally_owned_data_from(displacement);
  src.update_ghost_values();

  HomogenizationIntegrals<dim> integrals;

  // volume integrals
  IntegratorCell integrator(matrix_free,
                            this->operator_data.dof_index_inhomogeneous,
                            this->operator_data.quad_index);

  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    // sets the material of the current cell batch
    reinit_cell_nonlinear(integrator, cell);
    std::shared_ptr<Material<dim, Number>> const material = this->material_handler.get_material();

    integrator.gather_evaluate(src, dealii::EvaluationFlags::gradients);

    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      tensor const           Grad_d = get_displacement_gradient(integrator, q);
      tensor const           F      = compute_F(Grad_d);
      scalar const           J      = determinant(F);
      symmetric_tensor const S      = material->second_piola_kirchhoff_stress_eval(Grad_d, cell, q);
      tensor const           P      = F * S;
      tensor const           cofactor_F = J * transpose(invert(F));
      scalar const           JxW        = integrator.JxW(q);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        for(unsigned int i = 0; i < dim; ++i)
        {
          for(unsigned int j = 0; j < dim; ++j)
          {
            integrals.first_piola_kirchhoff_stress[i][j] += P[i][j][v] * JxW[v];
            integrals.cofactor_deformation_gradient[i][j] += cofactor_F[i][j][v] * JxW[v];
          }
        }
        integrals.volume_reference += JxW[v];
        integrals.volume_current += J[v] * JxW[v];
      }
    }
  }

  // Boundary terms: area of the boundaries in area_boundary_ids and, on the surfactant boundaries,
  // the surface stress of the surface tension. The surfactant model requires the positive time step
  // size of a nonlinear solve. Before the first solve (e.g., postprocessing of the initial
  // condition), the surface tension is still ramped from zero and its stress is not evaluated. As
  // in the boundary face loops of the operator evaluation, the material set by the last cell batch
  // is used, which assumes a single material for the surfactant.
  auto alveolar_surfactant = dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
    this->material_handler.get_material().get());

  bool const evaluate_surface_tension = this->time_step_size > 0.0;

  IntegratorFace integrator_face(matrix_free,
                                 true,
                                 this->operator_data.dof_index_inhomogeneous,
                                 this->operator_data.quad_index);

  unsigned int const face_begin = matrix_free.n_inner_face_batches();
  unsigned int const face_end   = face_begin + matrix_free.n_boundary_face_batches();

  for(unsigned int face = face_begin; face < face_end; ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);

    bool const is_area_boundary = area_boundary_ids.find(boundary_id) != area_boundary_ids.end();
    bool const is_surfactant_boundary =
      alveolar_surfactant != nullptr and
      alveolar_surfactant->get_surfactant_model().is_surfactant_boundary(boundary_id);

    if(not(is_area_boundary or is_surfactant_boundary))
      continue;

    this->reinit_boundary_face(integrator_face, face);
    integrator_face.gather_evaluate(src, dealii::EvaluationFlags::gradients);

    scalar const surface_area = calculate_surface_area(integrator_face);

    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_face.n_q_points; ++q)
    {
      tensor const Grad_d = get_displacement_gradient(integrator_face, q);
      vector const N      = integrator_face.normal_vector(q);

      tensor const F          = compute_F(Grad_d);
      scalar const area_ratio = (determinant(F) * transpose(invert(F)) * N).norm();
      scalar const JxW        = integrator_face.JxW(q);

      // P_gamma = gamma da/dA (I - n x n) F^{-T}, i.e., tr(P_gamma F^T) = (dim - 1) gamma da/dA
      tensor P_gamma;
      scalar gamma_area_ratio = dealii::make_vectorized_array<Number>(0.0);
      if(is_surfactant_boundary and evaluate_surface_tension)
      {
        P_gamma = alveolar_surfactant->get_surfactant_model().surface_tension_1PK(
          Grad_d, N, surface_area, this->time, this->time_step_size, face);
        gamma_area_ratio = dealii::trace(P_gamma * transpose(F)) / static_cast<Number>(dim - 1);
      }

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        if(is_area_boundary)
        {
          integrals.area_reference += JxW[v];
          integrals.area_current += area_ratio[v] * JxW[v];
        }

        if(is_surfactant_boundary)
        {
          for(unsigned int i = 0; i < dim; ++i)
            for(unsigned int j = 0; j < dim; ++j)
              integrals.surface_tension_stress[i][j] += P_gamma[i][j][v] * JxW[v];

          integrals.surface_tension_area += gamma_area_ratio[v] * JxW[v];
          integrals.surfactant_area_reference += JxW[v];
          integrals.surfactant_area_current += area_ratio[v] * JxW[v];
        }
      }
    }
  }

  MPI_Comm const mpi_comm =
    matrix_free.get_dof_handler(this->operator_data.dof_index).get_mpi_communicator();

  integrals.first_piola_kirchhoff_stress =
    dealii::Utilities::MPI::sum(integrals.first_piola_kirchhoff_stress, mpi_comm);
  integrals.cofactor_deformation_gradient =
    dealii::Utilities::MPI::sum(integrals.cofactor_deformation_gradient, mpi_comm);
  integrals.surface_tension_stress =
    dealii::Utilities::MPI::sum(integrals.surface_tension_stress, mpi_comm);
  integrals.volume_reference = dealii::Utilities::MPI::sum(integrals.volume_reference, mpi_comm);
  integrals.volume_current   = dealii::Utilities::MPI::sum(integrals.volume_current, mpi_comm);
  integrals.surfactant_area_reference =
    dealii::Utilities::MPI::sum(integrals.surfactant_area_reference, mpi_comm);
  integrals.surfactant_area_current =
    dealii::Utilities::MPI::sum(integrals.surfactant_area_current, mpi_comm);
  integrals.surface_tension_area =
    dealii::Utilities::MPI::sum(integrals.surface_tension_area, mpi_comm);
  integrals.area_reference = dealii::Utilities::MPI::sum(integrals.area_reference, mpi_comm);
  integrals.area_current   = dealii::Utilities::MPI::sum(integrals.area_current, mpi_comm);

  return integrals;
}

template<int dim, typename Number>
typename NonLinearOperator<dim, Number>::VectorType const &
NonLinearOperator<dim, Number>::get_solution_linearization() const
{
  return displacement_lin;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::apply(VectorType & dst, VectorType const & src) const
{
  AssertThrow(not this->is_dg, dealii::ExcMessage("NonLinearOperator::apply supports CG only"));

  if(this->operator_data.spatial_integration)
  {
    // Compute matrix-vector product. Constrained degrees of freedom in the src-vector will not be
    // used. The function read_dof_values() (or gather_evaluate()) uses the homogeneous boundary
    // data passed to MatrixFree via AffineConstraints with the standard "dof_index".
    this->matrix_free_spatial.cell_loop(&This::cell_loop, this, dst, src, true);

    // Constrained degree of freedom are not removed from the system of equations.
    // Instead, we set the diagonal entries of the matrix to 1 for these constrained
    // degrees of freedom. This means that we simply copy the constrained values to the
    // dst vector.
    for(unsigned int const constrained_index :
        this->matrix_free_spatial.get_constrained_dofs(this->operator_data.dof_index))
    {
      dst.local_element(constrained_index) = src.local_element(constrained_index);
    }
  }
  else if(AlveolarSurfactantInterface<dim, Number> * alveolar_surfactant =
            dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
              this->material_handler.get_material().get());
          alveolar_surfactant != nullptr

  )
  {
    // Compute matrix-vector product. Constrained degrees of freedom in the src-vector will not
    // be used. The function read_dof_values() (or gather_evaluate()) uses the homogeneous boundary
    // data passed to MatrixFree via AffineConstraints with the standard "dof_index".
    this->matrix_free->loop(&This::cell_loop,
                            &This::face_loop,
                            &This::boundary_face_loop_hom_operator,
                            this,
                            dst,
                            src,
                            true);

    // Constrained degree of freedom are not removed from the system of equations.
    // Instead, we set the diagonal entries of the matrix to 1 for these constrained
    // degrees of freedom. This means that we simply copy the constrained values to the
    // dst vector.
    for(unsigned int const constrained_index :
        this->matrix_free->get_constrained_dofs(this->operator_data.dof_index))
    {
      dst.local_element(constrained_index) = src.local_element(constrained_index);
    }
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::apply(dst, src);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::apply_add(VectorType & dst, VectorType const & src) const
{
  (void)dst;
  (void)src;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::apply_add not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::rhs(VectorType & dst) const
{
  (void)dst;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::rhs not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::rhs_add(VectorType & dst) const
{
  (void)dst;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::rhs_add not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate(VectorType & dst, VectorType const & src) const
{
  (void)dst;
  (void)src;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::evaluate not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate_add(VectorType & dst, VectorType const & src) const
{
  (void)dst;
  (void)src;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::evaluate_add not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::add_diagonal(VectorType & diagonal) const
{
  AssertThrow(not this->is_dg,
              dealii::ExcMessage("NonLinearOperator::add_diagonal supports CG only"));

  if(this->operator_data.spatial_integration)
  {
    dealii::MatrixFreeTools::
      compute_diagonal<dim, -1, 0, dim /* n_components */, Number, dealii::VectorizedArray<Number>>(
        this->matrix_free_spatial,
        diagonal,
        [&](auto & integrator) -> void
        {
          // TODO: this is currently done for every column, but would only be necessary
          // once per cell
          this->reinit_cell_derived(integrator, integrator.get_current_cell_index());

          integrator.evaluate(this->integrator_flags.cell_evaluate);

          this->do_cell_integral(integrator);

          integrator.integrate(this->integrator_flags.cell_integrate);
        },
        this->operator_data.dof_index,
        this->operator_data.quad_index);
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::add_diagonal(diagonal);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::reinit_cell_nonlinear(IntegratorCell &   integrator,
                                                      unsigned int const cell) const
{
  integrator.reinit(cell);

  this->material_handler.reinit(*this->matrix_free, cell);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_nonlinear(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  // Note that `cache_level` does not play a role here, as the residual
  // is evaluated with `src` in any case.
  IntegratorCell integrator_inhom(matrix_free,
                                  this->operator_data.dof_index_inhomogeneous,
                                  this->operator_data.quad_index);

  IntegratorCell integrator(matrix_free,
                            this->operator_data.dof_index,
                            this->operator_data.quad_index);

  auto const unsteady_flag = this->operator_data.unsteady ? dealii::EvaluationFlags::values :
                                                            dealii::EvaluationFlags::nothing;

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    reinit_cell_nonlinear(integrator_inhom, cell);
    integrator.reinit(cell);

    // Evaluating the stress terms requires interpolation in the reference
    // configuration. Since we call cell_loop_nonlinear() on the most recent
    // iterate, this is only needed for the spatial integration approach.
    if(this->operator_data.spatial_integration and
       (not this->operator_data.force_material_residual))
    {
      integrator_lin->reinit(cell);
      integrator_lin->read_dof_values(displacement_lin);
      integrator_lin->evaluate(dealii::EvaluationFlags::gradients);
    }

    integrator_inhom.gather_evaluate(src, unsteady_flag | dealii::EvaluationFlags::gradients);

    do_cell_integral_nonlinear(integrator_inhom);

    // make sure that we do not write into Dirichlet degrees of freedom
    integrator_inhom.integrate(unsteady_flag | dealii::EvaluationFlags::gradients,
                               integrator.begin_dof_values());
    integrator.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_cell_linearization_data(
  VectorType const & linearization_vector) const
{
  if(this->operator_data.cache_level > 0)
  {
    VectorType dummy;
    this->matrix_free->cell_loop(&This::cell_loop_set_linearization_data,
                                 this,
                                 dummy,
                                 linearization_vector);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_set_linearization_data(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;

  std::shared_ptr<Material<dim, Number>> material = this->material_handler.get_material();

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    integrator_lin->reinit(cell);
    this->material_handler.reinit(*this->matrix_free, cell);

    integrator_lin->read_dof_values(src);
    integrator_lin->evaluate(dealii::EvaluationFlags::gradients);

    material->do_set_cell_linearization_data(integrator_lin,
                                             macroscopic_displacement_gradient_vectorized,
                                             cell);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_valid_deformation(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  Number &                                dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorCell integrator(matrix_free,
                            this->operator_data.dof_index_inhomogeneous,
                            this->operator_data.quad_index);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    reinit_cell_nonlinear(integrator, cell);

    integrator.gather_evaluate(src, dealii::EvaluationFlags::gradients);

    // loop over all quadrature points
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      // material displacement gradient
      tensor const Grad_d = get_displacement_gradient(integrator, q);

      // material deformation gradient
      tensor const F = compute_F(Grad_d);
      scalar const J = determinant(F);
      for(unsigned int v = 0; v < J.size(); ++v)
      {
        // if deformation is invalid, add a positive value to dst
        if(J[v] <= 0.0)
        {
          dst += 1.0;
        }
      }
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::face_loop_nonlinear(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::face_loop(dealii::MatrixFree<dim, Number> const & matrix_free,
                                          VectorType &                            dst,
                                          VectorType const &                      src,
                                          Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;
}


template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::boundary_face_loop_nonlinear(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorFace integrator_m_inhom(matrix_free,
                                    true,
                                    this->operator_data.dof_index_inhomogeneous,
                                    this->operator_data.quad_index);

  IntegratorFace integrator_m = IntegratorFace(matrix_free,
                                               true,
                                               this->operator_data.dof_index,
                                               this->operator_data.quad_index);

  // apply Neumann BCs
  for(unsigned int face = range.first; face < range.second; face++)
  {
    this->reinit_boundary_face(integrator_m_inhom, face);
    integrator_m.reinit(face);

    // In case of a pull-back of the traction vector, we need to evaluate
    // the displacement gradient to obtain the surface area ratio da/dA.
    // We write the integrator flags explicitly in this case since they
    // depend on the parameter pull_back_traction.

    //! TODO Just always evaluate the gradients.. to be solved later
    integrator_m_inhom.gather_evaluate(src,
                                       dealii::EvaluationFlags::values |
                                         dealii::EvaluationFlags::gradients);

    do_boundary_integral_continuous(integrator_m_inhom, matrix_free.get_boundary_id(face));

    // make sure that we do not write into Dirichlet degrees of freedom
    dealii::EvaluationFlags::EvaluationFlags face_integration_flags =
      this->integrator_flags.face_integrate;

    // If material is alveolar tissue, then we will have to integrate gradient contributions.
    if(AlveolarSurfactantInterface<dim, Number> * alveolar_surfactant =
         dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
           this->material_handler.get_material().get());
       alveolar_surfactant != nullptr)
    {
      face_integration_flags = face_integration_flags | dealii::EvaluationFlags::gradients;
    }
    integrator_m_inhom.integrate(face_integration_flags, integrator_m.begin_dof_values());

    integrator_m.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::boundary_face_loop_hom_operator(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorFace integrator_m = IntegratorFace(matrix_free,
                                               true,
                                               this->operator_data.dof_index,
                                               this->operator_data.quad_index);


  for(unsigned int face = range.first; face < range.second; face++)
  {
    this->reinit_boundary_face(integrator_m, face);
    face_integrator_lin->reinit(face);
    face_integrator_lin->read_dof_values(displacement_lin);

    //! TODO Always evaluating gradients...
    face_integrator_lin->evaluate(dealii::EvaluationFlags::values |
                                  dealii::EvaluationFlags::gradients);

    integrator_m.gather_evaluate(src,
                                 dealii::EvaluationFlags::values |
                                   dealii::EvaluationFlags::gradients);

    do_boundary_integral_surface_tension_stiffness(integrator_m, matrix_free.get_boundary_id(face));

    integrator_m.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_boundary_integral_continuous(
  IntegratorFace &                   integrator,
  dealii::types::boundary_id const & boundary_id) const
{
  BoundaryType boundary_type = this->operator_data.bc->get_boundary_type(boundary_id);

  unsigned int const face_id = integrator.get_cell_or_face_batch_id();


  auto alveolar_surfactant = dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
    this->material_handler.get_material().get());

  scalar surface_area = dealii::make_vectorized_array<Number>(0.0);
  if(alveolar_surfactant)
  {
    surface_area = calculate_surface_area(integrator);
  }

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    auto traction = calculate_neumann_value<dim, Number>(
      q, integrator, boundary_type, boundary_id, this->operator_data.bc, this->time);


    if(this->operator_data.pull_back_traction)
    {
      tensor const F = compute_F(get_displacement_gradient(integrator, q));
      vector const N = integrator.normal_vector(q);
      // da/dA * n = det F F^{-T} * N := n_star
      // -> da/dA = n_star.norm()
      vector const n_star = determinant(F) * transpose(invert(F)) * N;
      // t_0 = da/dA * t
      traction *= n_star.norm();
    }

    integrator.submit_value(-traction, q);

    // If material is alveolar                    tissue,
    //   then we will go into the surface tension contribution
    if(alveolar_surfactant)
    {
      tensor surface_tension_1PK;
      if(alveolar_surfactant->get_surfactant_model().is_surfactant_boundary(boundary_id))
      {
        surface_tension_1PK = alveolar_surfactant->get_surfactant_model().surface_tension_1PK(
          get_displacement_gradient(integrator, q),
          integrator.normal_vector(q),
          surface_area,
          this->time,
          this->time_step_size,
          face_id);
      }


      integrator.submit_gradient(surface_tension_1PK, q);
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_boundary_integral_surface_tension_stiffness(
  IntegratorFace &                   integrator,
  dealii::types::boundary_id const & boundary_id) const
{
  auto alveolar_surfactant = dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
    this->material_handler.get_material().get());

  if(!alveolar_surfactant)
  {
    return;
  }

  unsigned int const face_id = integrator.get_cell_or_face_batch_id();

  scalar const surface_area = calculate_surface_area(*face_integrator_lin);
  scalar const surface_area_increment =
    calculate_surface_area_increment(*face_integrator_lin, integrator);

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    tensor const Grad_d_lin = get_displacement_gradient(*face_integrator_lin, q);
    tensor const Grad_delta = integrator.get_gradient(q);

    vector const N_lin = face_integrator_lin->normal_vector(q);

    tensor delta_P_gamma;
    if(alveolar_surfactant->get_surfactant_model().is_surfactant_boundary(boundary_id))
    {
      delta_P_gamma =
        alveolar_surfactant->get_surfactant_model().surface_tension_1PK_displacement_derivative(
          Grad_delta,
          Grad_d_lin,
          N_lin,
          surface_area,
          surface_area_increment,
          this->time,
          this->time_step_size,
          face_id);
    }

    integrator.submit_gradient(delta_P_gamma, q);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                    unsigned int const cell) const
{
  Base::reinit_cell_derived(integrator, cell);

  integrator_lin->reinit(cell);

  integrator_lin->read_dof_values(displacement_lin);
  integrator_lin->evaluate(dealii::EvaluationFlags::gradients);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_cell_integral_nonlinear(IntegratorCell & integrator) const
{
  std::shared_ptr<Material<dim, Number>> material = this->material_handler.get_material();

  unsigned int constexpr check_type = 0;
  AssertThrow(this->operator_data.check_type == 0,
              dealii::ExcMessage("A `check_type` > 0 is currently not implemented here."));

  if(this->operator_data.spatial_integration and (not this->operator_data.force_material_residual))
  {
    // Evaluate the residual operator in the spatial configuration.
    if(this->operator_data.stable_formulation)
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
        scalar const Jm1_lin =
          compute_modified_Jm1<dim, Number, check_type, true /* stable_formulation */>(Grad_d_lin);
        scalar const           one_over_J_lin = 1.0 / (Jm1_lin + 1.0);
        symmetric_tensor const tau_lin =
          material->kirchhoff_stress_eval(Grad_d_lin, integrator.get_current_cell_index(), q);

        integrator.submit_gradient(tau_lin * one_over_J_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value((this->scaling_factor_mass * this->operator_data.density *
                                   one_over_J_lin) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
    else
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
        scalar const Jm1_lin =
          compute_modified_Jm1<dim, Number, check_type, true /* stable_formulation */>(Grad_d_lin);
        scalar const           one_over_J_lin = 1.0 / (Jm1_lin + 1.0);
        symmetric_tensor const tau_lin =
          material->kirchhoff_stress_eval(Grad_d_lin, integrator.get_current_cell_index(), q);

        integrator.submit_gradient(tau_lin * one_over_J_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                   one_over_J_lin) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
  }
  else
  {
    // Evaluate the residual operator in the material configuration.
    // `integrator_lin` is not initialized on this cell, since we call
    // this cell loop only on the most recent iterate.
    if(this->operator_data.stable_formulation)
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const Grad_d_lin = get_displacement_gradient(integrator, q);
        tensor const F_lin =
          compute_modified_F<dim, Number, check_type, true /* stable_formulation */>(Grad_d_lin);
        symmetric_tensor const S_lin =
          material->second_piola_kirchhoff_stress_eval(Grad_d_lin,
                                                       integrator.get_current_cell_index(),
                                                       q);

        integrator.submit_gradient(F_lin * S_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
    else
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const Grad_d_lin = get_displacement_gradient(integrator, q);
        tensor const F_lin =
          compute_modified_F<dim, Number, check_type, false /* stable_formulation */>(Grad_d_lin);
        symmetric_tensor const S_lin =
          material->second_piola_kirchhoff_stress_eval(Grad_d_lin,
                                                       integrator.get_current_cell_index(),
                                                       q);

        integrator.submit_gradient(F_lin * S_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  std::shared_ptr<Material<dim, Number>> material = this->material_handler.get_material();

  unsigned int constexpr check_type = 0;
  AssertThrow(this->operator_data.check_type == 0,
              dealii::ExcMessage("A `check_type` > 0 is currently not implemented here."));

  AssertThrow(this->operator_data.cache_level < 3,
              dealii::ExcMessage("We expect a `cache_level` in [0,1,2]."));

  if(this->operator_data.spatial_integration)
  {
    // Evaluate the linearized operator in the spatial configuration.
    if(this->operator_data.cache_level == 0)
    {
      if(this->operator_data.stable_formulation)
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const           Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
          tensor const           grad_delta = integrator.get_gradient(q);
          symmetric_tensor const delta_tau  = material->contract_with_J_times_C(
            symmetrize(grad_delta), Grad_d_lin, integrator.get_current_cell_index(), q);
          scalar const Jm1_lin =
            compute_modified_Jm1<dim, Number, check_type, true /* stable_formulation */>(
              Grad_d_lin);
          scalar const           one_over_J_lin = 1.0 / (Jm1_lin + 1.0);
          symmetric_tensor const tau_lin =
            material->kirchhoff_stress(Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                     one_over_J_lin) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
      else
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const           Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
          tensor const           grad_delta = integrator.get_gradient(q);
          symmetric_tensor const delta_tau  = material->contract_with_J_times_C(
            symmetrize(grad_delta), Grad_d_lin, integrator.get_current_cell_index(), q);
          scalar const Jm1_lin =
            compute_modified_Jm1<dim, Number, check_type, false /* stable_formulation */>(
              Grad_d_lin);
          scalar const           one_over_J_lin = 1.0 / (Jm1_lin + 1.0);
          symmetric_tensor const tau_lin =
            material->kirchhoff_stress(Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                     one_over_J_lin) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
    }
    else if(this->operator_data.cache_level == 1)
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const           Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
        tensor const           grad_delta = integrator.get_gradient(q);
        symmetric_tensor const delta_tau  = material->contract_with_J_times_C(
          symmetrize(grad_delta), Grad_d_lin, integrator.get_current_cell_index(), q);
        scalar const one_over_J_lin = material->one_over_J(integrator.get_current_cell_index(), q);
        symmetric_tensor const tau_lin =
          material->kirchhoff_stress(Grad_d_lin, integrator.get_current_cell_index(), q);

        integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                   one_over_J_lin) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
    else
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const           grad_delta = integrator.get_gradient(q);
        symmetric_tensor const delta_tau =
          material->contract_with_J_times_C(symmetrize(grad_delta),
                                            integrator.get_current_cell_index(),
                                            q);
        scalar const one_over_J_lin = material->one_over_J(integrator.get_current_cell_index(), q);
        symmetric_tensor const tau_lin =
          material->kirchhoff_stress(integrator.get_current_cell_index(), q);
        integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                   one_over_J_lin) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
  }
  else
  {
    // Evaluate the linearized operator in the material configuration.
    if(this->operator_data.cache_level < 2)
    {
      if(this->operator_data.stable_formulation)
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
          tensor const Grad_delta = integrator.get_gradient(q);
          tensor const F_lin =
            compute_modified_F<dim, Number, check_type, true /* stable_formulation */>(Grad_d_lin);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(Grad_d_lin,
                                                    integrator.get_current_cell_index(),
                                                    q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
      else
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const Grad_d_lin = get_displacement_gradient(*integrator_lin, q);
          tensor const Grad_delta = integrator.get_gradient(q);
          tensor const F_lin =
            compute_modified_F<dim, Number, check_type, false /* stable_formulation */>(Grad_d_lin);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(Grad_d_lin,
                                                    integrator.get_current_cell_index(),
                                                    q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
    }
    else
    {
      if(this->operator_data.stable_formulation)
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          // TODO: compare these variants.
          // tensor const Grad_d_lin = integrator_lin->get_gradient(q);
          tensor const Grad_d_lin =
            material->gradient_displacement(integrator.get_current_cell_index(), q);

          tensor const Grad_delta = integrator.get_gradient(q);
          tensor const F_lin =
            compute_modified_F<dim, Number, check_type, true /*stable_formulation*/>(Grad_d_lin);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(integrator.get_current_cell_index(), q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
      else
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          // TODO: compare these variants.
          // tensor const Grad_d_lin = integrator_lin->get_gradient(q);
          tensor const Grad_d_lin =
            material->gradient_displacement(integrator.get_current_cell_index(), q);

          tensor const Grad_delta = integrator.get_gradient(q);
          tensor const F_lin =
            compute_modified_F<dim, Number, check_type, false /*stable_formulation*/>(Grad_d_lin);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(integrator.get_current_cell_index(), q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop(dealii::MatrixFree<dim, Number> const & matrix_free,
                                          VectorType &                            dst,
                                          VectorType const &                      src,
                                          Range const &                           range) const
{
  if(this->operator_data.spatial_integration)
  {
    IntegratorCell integrator = IntegratorCell(this->matrix_free_spatial,
                                               this->operator_data.dof_index,
                                               this->operator_data.quad_index);

    for(auto cell = range.first; cell < range.second; ++cell)
    {
      integrator.reinit(cell);
      this->reinit_cell_derived(integrator, cell);

      integrator.gather_evaluate(src, this->integrator_flags.cell_evaluate);

      this->do_cell_integral(integrator);

      integrator.integrate_scatter(this->integrator_flags.cell_integrate, dst);
    }
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::cell_loop(matrix_free, dst, src, range);
  }
}

template<int dim, typename Number>
template<typename SparseMatrix>
void
NonLinearOperator<dim, Number>::internal_calculate_system_matrix_surface_tension(
  SparseMatrix & system_matrix) const
{
  auto const cell_operation =
    [&](auto const & matrix_free, auto & dst, auto const & src, auto range) {
      this->cell_loop_calculate_system_matrix(matrix_free, dst, src, range);
    };

  // no contributions of interior faces for continuous elements
  auto const face_operation = [](auto const &, auto &, auto const &, auto) {};

  auto const boundary_operation =
    [&](auto const & matrix_free, auto & dst, auto const &, auto range) {
      this->boundary_face_loop_calculate_system_matrix_surface_tension(matrix_free, dst, range);
    };

  this->matrix_free->template loop<SparseMatrix, SparseMatrix>(
    cell_operation, face_operation, boundary_operation, system_matrix, system_matrix);

  // communicate overlapping matrix parts
  system_matrix.compress(dealii::VectorOperation::add);
}

template<int dim, typename Number>
template<typename SparseMatrix>
void
NonLinearOperator<dim, Number>::boundary_face_loop_calculate_system_matrix_surface_tension(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  SparseMatrix &                          dst,
  Range const &                           range) const
{
  unsigned int constexpr n_lanes = dealii::VectorizedArray<Number>::size();

  auto const & surfactant =
    dynamic_cast<AlveolarSurfactantInterface<dim, Number> &>(*this->material_handler.get_material())
      .get_surfactant_model();

  IntegratorFace integrator_m(matrix_free,
                              true,
                              this->operator_data.dof_index,
                              this->operator_data.quad_index);

  unsigned int const dofs_per_cell = integrator_m.dofs_per_cell;

  // The shape functions of continuous elements are not ordered lexicographically.
  std::vector<unsigned int> const & lexicographic_numbering =
    matrix_free.get_shape_info(this->operator_data.dof_index).lexicographic_numbering;

  for(unsigned int face = range.first; face < range.second; ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    if(not surfactant.is_surfactant_boundary(boundary_id))
      continue;

    this->reinit_boundary_face(integrator_m, face);
    face_integrator_lin->reinit(face);
    face_integrator_lin->read_dof_values(displacement_lin);
    face_integrator_lin->evaluate(dealii::EvaluationFlags::values |
                                  dealii::EvaluationFlags::gradients);

    scalar const surface_area = calculate_surface_area(*face_integrator_lin);

    std::array<dealii::FullMatrix<double>, n_lanes> matrices;
    matrices.fill(dealii::FullMatrix<double>(dofs_per_cell, dofs_per_cell));

    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int j = 0; j < dofs_per_cell; ++j)
    {
      // j-th unit vector
      for(unsigned int i = 0; i < dofs_per_cell; ++i)
        integrator_m.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(i == j);

      integrator_m.evaluate(dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);

      scalar const surface_area_increment =
        calculate_surface_area_increment(*face_integrator_lin, integrator_m);

      for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
      {
        integrator_m.submit_gradient(
          surfactant.surface_tension_1PK_displacement_derivative_positive_part(
            integrator_m.get_gradient(q),
            get_displacement_gradient(*face_integrator_lin, q),
            face_integrator_lin->normal_vector(q),
            surface_area,
            surface_area_increment,
            this->time,
            this->time_step_size,
            face),
          q);
      }

      integrator_m.integrate(dealii::EvaluationFlags::gradients);

      for(unsigned int i = 0; i < dofs_per_cell; ++i)
        for(unsigned int v = 0; v < n_filled_lanes; ++v)
          matrices[v](i, j) = integrator_m.begin_dof_values()[i][v];
    }

    for(unsigned int v = 0; v < n_filled_lanes; ++v)
    {
      unsigned int const cell_index = matrix_free.get_face_info(face).cells_interior[v];
      auto const cell = matrix_free.get_cell_iterator(cell_index / n_lanes, cell_index % n_lanes);

      std::vector<dealii::types::global_dof_index> dof_indices(dofs_per_cell);
      std::vector<dealii::types::global_dof_index> dof_indices_lexicographic(dofs_per_cell);
      if(matrix_free.get_mg_level() != dealii::numbers::invalid_unsigned_int)
        cell->get_mg_dof_indices(dof_indices);
      else
        cell->get_dof_indices(dof_indices);
      for(unsigned int i = 0; i < dofs_per_cell; ++i)
        dof_indices_lexicographic[i] = dof_indices[lexicographic_numbering[i]];

      this->constraint_double.distribute_local_to_global(matrices[v],
                                                         dof_indices_lexicographic,
                                                         dst);
    }
  }
}

#ifdef DEAL_II_WITH_TRILINOS
template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::calculate_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix) const
{
  if(this->operator_data.spatial_integration)
  {
    this->matrix_free_spatial.cell_loop(&This::cell_loop_calculate_system_matrix,
                                        this,
                                        system_matrix,
                                        system_matrix);

    // communicate overlapping matrix parts
    system_matrix.compress(dealii::VectorOperation::add);
  }
  else if(dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
            this->material_handler.get_material().get()) != nullptr)
  {
    internal_calculate_system_matrix_surface_tension(system_matrix);
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::internal_calculate_system_matrix(
      system_matrix);
  }
}
#endif

#ifdef DEAL_II_WITH_PETSC
template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::calculate_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const
{
  if(this->operator_data.spatial_integration)
  {
    this->matrix_free_spatial.cell_loop(&This::cell_loop_calculate_system_matrix,
                                        this,
                                        system_matrix,
                                        system_matrix);

    // communicate overlapping matrix parts
    system_matrix.compress(dealii::VectorOperation::add);
  }
  else if(dynamic_cast<AlveolarSurfactantInterface<dim, Number> *>(
            this->material_handler.get_material().get()) != nullptr)
  {
    internal_calculate_system_matrix_surface_tension(system_matrix);
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::internal_calculate_system_matrix(
      system_matrix);
  }
}
#endif

template class NonLinearOperator<2, float>;
template class NonLinearOperator<2, double>;

template class NonLinearOperator<3, float>;
template class NonLinearOperator<3, double>;

} // namespace Structure
} // namespace ExaDG
