/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2025 by the ExaDG authors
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

#ifndef STRUCTURE_ALVEOLAR_TISSUE
#define STRUCTURE_ALVEOLAR_TISSUE

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/bounding_box.h>
#include <deal.II/grid/grid_tools.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/structure/material/library/alveolar_tissue.h>
#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/utilities/create_directories.h>

/*
 * Quasi-static stretching of a sample of alveolar tissue (external tetrahedral mesh, e.g.,
 * segmented from images) with a hyperelastic Ogden material and without surface tension.
 *
 * The mesh is a box cut out of the tissue with flat faces normal to the coordinate axes. The low
 * box faces are symmetry planes, the high box faces are displaced in normal direction according to
 * the prescribed macroscopic stretches, and the material slides tangentially on all box faces. The
 * surfaces of the alveoli are traction free. Units: mm, g, s, i.e., stresses in Pa.
 */

namespace ExaDG
{
namespace Structure
{
namespace
{
// boundary ids: surfaces of the alveoli and faces of the box
constexpr dealii::types::boundary_id BOUNDARY_ALVEOLUS  = 1;
constexpr dealii::types::boundary_id BOUNDARY_BOX_LOW   = 2; // low x, y, z -> 2, 3, 4
constexpr dealii::types::boundary_id BOUNDARY_BOX_HIGH  = 5; // high x, y, z -> 5, 6, 7
constexpr dealii::types::material_id MATERIAL_ID_TISSUE = 1;

// macroscopic stretch at the given load factor in [0, 1]
inline double
macroscopic_stretch(double const load_factor, double const final_stretch)
{
  return 1.0 + load_factor * (final_stretch - 1.0);
}
} // namespace

// Displacement of a high box face in its normal direction. The load factor is passed as time.
template<int dim>
class BoxFaceDisplacement : public dealii::Function<dim>
{
public:
  BoxFaceDisplacement(unsigned int const direction,
                      double const       final_stretch,
                      double const       box_length)
    : dealii::Function<dim>(dim, 0.0),
      direction(direction),
      final_stretch(final_stretch),
      box_length(box_length)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    (void)p;

    if(c != direction)
      return 0.0;

    return (macroscopic_stretch(this->get_time(), final_stretch) - 1.0) * box_length;
  }

private:
  unsigned int const direction;
  double const       final_stretch;
  double const       box_length;
};

/*
 * Computes the macroscopic first Piola-Kirchhoff stress, i.e., the average over the box with the
 * reference volume V_0 including the air, P_macro = 1/V_0 int_{solid} P dV. The columns of the
 * output file are the same as those of the application alveolar_hex.
 */
template<int dim, typename Number>
class PostProcessorTissue : public PostProcessor<dim, Number>
{
private:
  typedef PostProcessor<dim, Number>                     Base;
  typedef typename PostProcessorBase<Number>::VectorType VectorType;

public:
  PostProcessorTissue(PostProcessorData<dim> const & pp_data,
                      MPI_Comm const &               mpi_comm,
                      bool const                     write_file,
                      std::string const &            filename,
                      double const                   box_volume,
                      std::vector<double> const &    final_stretches)
    : Base(pp_data, mpi_comm),
      mpi_comm(mpi_comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      write_file(write_file and dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      filename(filename),
      box_volume(box_volume),
      final_stretches(final_stretches),
      pde_operator(nullptr)
  {
  }

  using Base::setup;

  void
  setup(Operator<dim, Number> const & pde_operator_in) final
  {
    pde_operator = &pde_operator_in;

    Base::setup(pde_operator_in);

    if(write_file)
    {
      std::ofstream file(filename, std::ios::trunc);
      file << "# Macroscopic quantities, reference volume of the box V_0 = " << box_volume
           << " (units: mm, g, s; stress in Pa)." << std::endl
           << "# Columns: load factor, alveolar pressure (zero), macroscopic deformation gradient "
           << "F_ij (row-major), macroscopic first Piola-Kirchhoff stress P_ij (row-major), "
           << "reference and current solid volume, current air volume, current porosity, reference "
           << "and current alveolar surface area, mean surface tension (zero)." << std::endl;
    }
  }

  void
  do_postprocessing(VectorType const &     solution,
                    double const           load_factor,
                    types::time_step const step_number) final
  {
    AssertThrow(pde_operator != nullptr, dealii::ExcMessage("Call setup() first."));

    Base::do_postprocessing(solution, load_factor, step_number);

    HomogenizationIntegrals<dim> const integrals =
      pde_operator->compute_homogenization_integrals(solution, load_factor, {BOUNDARY_ALVEOLUS});

    dealii::Tensor<2, dim> const P = integrals.first_piola_kirchhoff_stress / box_volume;

    dealii::Tensor<2, dim> F;
    for(unsigned int d = 0; d < dim; ++d)
      F[d][d] = macroscopic_stretch(load_factor, final_stretches[d]);

    double const volume_current     = dealii::determinant(F) * box_volume;
    double const air_volume_current = volume_current - integrals.volume_current;

    pcout << std::endl
          << "Macroscopic quantities (load factor = " << std::scientific << std::setprecision(4)
          << load_factor << "):" << std::endl
          << "  Volume ratio J:                            " << dealii::determinant(F) << std::endl
          << "  First Piola-Kirchhoff stress P (diagonal): ";
    for(unsigned int d = 0; d < dim; ++d)
      pcout << " " << std::setprecision(6) << P[d][d];
    pcout << std::endl;

    if(write_file)
    {
      std::ofstream file(filename, std::ios::app);
      file << std::scientific << std::setprecision(10) << load_factor << " " << 0.0;
      for(unsigned int i = 0; i < dim; ++i)
        for(unsigned int j = 0; j < dim; ++j)
          file << " " << F[i][j];
      for(unsigned int i = 0; i < dim; ++i)
        for(unsigned int j = 0; j < dim; ++j)
          file << " " << P[i][j];
      file << " " << integrals.volume_reference << " " << integrals.volume_current << " "
           << air_volume_current << " " << air_volume_current / volume_current << " "
           << integrals.area_reference << " " << integrals.area_current << " " << 0.0 << std::endl;
    }
  }

private:
  MPI_Comm const             mpi_comm;
  dealii::ConditionalOStream pcout;

  bool const                write_file;
  std::string const         filename;
  double const              box_volume;
  std::vector<double> const final_stretches;

  Operator<dim, Number> const * pde_operator;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    final_stretches.assign(dim, 1.0);
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("MeshScale",
                        mesh_scale,
                        "Factor applied to the coordinates of the mesh file to obtain mm, e.g., "
                        "1e-3 for a mesh in micrometres.");
      prm.add_parameter("FinalStretches",
                        final_stretches,
                        "Macroscopic stretches of the box in x, y, z at load factor 1. The "
                        "stretches increase linearly with the load factor.");
      prm.add_parameter("LoadIncrement",
                        load_increment,
                        "Load factor increment per load step, in (0, 1]. It is halved if a load "
                        "step can not be solved.");
      prm.add_parameter("OutputInterval", output_interval, "Load factor interval of vtu output.");
      prm.add_parameter("LinearSolverRelativeTolerance",
                        linear_solver_relative_tolerance,
                        "Relative tolerance of the linear solver in each Newton iteration.");
      prm.add_parameter("LinearSolverMaxIterations",
                        linear_solver_max_iterations,
                        "Maximum number of linear iterations in each Newton iteration.");
      prm.add_parameter("UpdatePreconditionerEveryNewtonIterations",
                        update_preconditioner_every_newton_iterations,
                        "Rebuild the AMG preconditioner every this many Newton iterations; large "
                        "values rebuild it once per load step.");
    }
    prm.leave_subsection();
  }

private:
  double mesh_scale = 1.0;

  std::vector<double> final_stretches;

  double load_increment  = 0.025;
  double output_interval = 0.25;

  double       linear_solver_relative_tolerance              = 1.e-3;
  unsigned int linear_solver_max_iterations                  = 2000;
  unsigned int update_preconditioner_every_newton_iterations = 100;

  // the box is the bounding box of the mesh, see create_grid()
  dealii::Point<dim> box_low;
  dealii::Point<dim> box_high;

  void
  set_parameters() final
  {
    AssertThrow(final_stretches.size() == dim and
                  *std::min_element(final_stretches.begin(), final_stretches.end()) > 0.0,
                dealii::ExcMessage("FinalStretches needs dim positive entries."));

    // MATHEMATICAL MODEL
    this->param.problem_type         = ProblemType::QuasiStatic;
    this->param.body_force           = false;
    this->param.large_deformation    = true;
    this->param.pull_back_body_force = false;
    this->param.pull_back_traction   = false;
    this->param.cache_level          = 1;

    // TEMPORAL DISCRETIZATION
    this->param.load_increment              = load_increment;
    this->param.postprocess_every_load_step = true;

    // SPATIAL DISCRETIZATION
    this->param.grid.file_name          = this->grid_parameters.file_name;
    this->param.grid.element_type       = ElementType::Simplex;
    this->param.grid.triangulation_type = TriangulationType::FullyDistributed;
    // a single process reads the (large) mesh and distributes it
    this->param.grid.n_processes_per_serial_triangulation = 0;
    this->param.grid.create_coarse_triangulations         = false;
    this->param.mapping_degree                            = 1;

    // SOLVER
    this->param.newton_solver_data = Newton::SolverData(100, 1.e-6, 1.e-6);
    this->param.solver             = Solver::CG;
    this->param.solver_data =
      SolverData(linear_solver_max_iterations, 1.e-6, linear_solver_relative_tolerance, 30);

    // PRECONDITIONER
    this->param.update_preconditioner                  = true;
    this->param.update_preconditioner_every_time_steps = 1;
    this->param.update_preconditioner_every_newton_iterations =
      update_preconditioner_every_newton_iterations;
    this->param.preconditioner = Preconditioner::AMG;

#ifdef DEAL_II_WITH_TRILINOS
    auto & amg_data                        = this->param.multigrid_data.coarse_problem.amg_data;
    amg_data.amg_operator_type             = AMGOperatorType::Elasticity;
    amg_data.ml_data.elliptic              = true;
    amg_data.ml_data.higher_order_elements = this->param.degree > 1;
    amg_data.ml_data.n_cycles              = 2;
    amg_data.ml_data.w_cycle               = false;
    amg_data.ml_data.aggregation_threshold = 1.e-4;
    amg_data.ml_data.smoother_sweeps       = 2;
    amg_data.ml_data.smoother_overlap      = 2;
    amg_data.ml_data.smoother_type         = "Chebyshev";
    amg_data.ml_data.coarse_type           = "Amesos-UMFPACK";
#endif
  }

  // Boundary ids of the mesh file are overwritten.
  static void
  set_boundary_ids(dealii::Triangulation<dim> & tria)
  {
    auto const [low, high] = dealii::GridTools::compute_bounding_box(tria).get_boundary_points();

    for(auto const & cell : tria.active_cell_iterators())
    {
      for(auto const & face : cell->face_iterators())
      {
        if(not face->at_boundary())
          continue;

        dealii::types::boundary_id id = BOUNDARY_ALVEOLUS;
        for(unsigned int d = 0; d < dim; ++d)
        {
          double const tol = 1.e-6 * (high[d] - low[d]);
          if(std::abs(face->center()[d] - low[d]) < tol)
            id = BOUNDARY_BOX_LOW + d;
          else if(std::abs(face->center()[d] - high[d]) < tol)
            id = BOUNDARY_BOX_HIGH + d;
        }

        face->set_all_boundary_ids(id);
      }
    }
  }

  // Determines the box on all processes (only one of them has read the mesh), checks that the mesh
  // has boundary faces on all faces of the box, and prints the size of the box and the boundaries.
  void
  initialize_box(dealii::Triangulation<dim> const & tria)
  {
    std::array<double, dim> low, high;
    low.fill(std::numeric_limits<double>::max());
    high.fill(std::numeric_limits<double>::lowest());

    unsigned int constexpr n_ids = BOUNDARY_BOX_HIGH + dim;
    std::vector<double> n_faces(n_ids, 0.0);
    std::vector<double> area(n_ids, 0.0);

    for(auto const & cell : tria.active_cell_iterators())
    {
      if(not cell->is_locally_owned())
        continue;

      for(unsigned int const v : cell->vertex_indices())
      {
        for(unsigned int d = 0; d < dim; ++d)
        {
          low[d]  = std::min(low[d], cell->vertex(v)[d]);
          high[d] = std::max(high[d], cell->vertex(v)[d]);
        }
      }

      for(auto const & face : cell->face_iterators())
      {
        if(face->at_boundary())
        {
          n_faces[face->boundary_id()] += 1.0;
          area[face->boundary_id()] += face->measure();
        }
      }
    }

    for(unsigned int d = 0; d < dim; ++d)
    {
      box_low[d]  = dealii::Utilities::MPI::min(low[d], this->mpi_comm);
      box_high[d] = dealii::Utilities::MPI::max(high[d], this->mpi_comm);
    }
    dealii::Utilities::MPI::sum(n_faces, this->mpi_comm, n_faces);
    dealii::Utilities::MPI::sum(area, this->mpi_comm, area);

    this->pcout << std::endl
                << "Box of the mesh (mm):" << std::endl
                << "  Low corner:  " << box_low << std::endl
                << "  High corner: " << box_high << std::endl
                << "  Boundary id: number of faces, area (1: alveolar, 2-4: low x, y, z faces of "
                << "the box, 5-7: high)" << std::endl;
    for(unsigned int id = BOUNDARY_ALVEOLUS; id < n_ids; ++id)
      this->pcout << "  " << id << ": " << static_cast<unsigned long long>(n_faces[id]) << ", "
                  << area[id] << std::endl;

    for(unsigned int d = 0; d < dim; ++d)
      AssertThrow(n_faces[BOUNDARY_BOX_LOW + d] > 0.0 and n_faces[BOUNDARY_BOX_HIGH + d] > 0.0,
                  dealii::ExcMessage(
                    "The mesh has no boundary faces on one of the faces of its bounding box. The "
                    "faces of the box have to be flat and normal to the coordinate axes."));
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const triangulation_creator =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements)
    {
      (void)periodic_face_pairs;
      (void)vector_local_refinements;

      GridUtilities::read_external_triangulation<dim>(tria, this->param.grid);
      dealii::GridTools::scale(mesh_scale, tria);

      for(auto const & cell : tria.active_cell_iterators())
        cell->set_material_id(MATERIAL_ID_TISSUE);

      set_boundary_ids(tria);

      if(global_refinements > 0)
        tria.refine_global(global_refinements);
    };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            triangulation_creator,
                                                            {} /* no local refinements */);

    initialize_box(*grid.triangulation);

    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  void
  set_boundary_descriptor() final
  {
    using Function = std::shared_ptr<dealii::Function<dim>>;

    auto const zero = [&]() { return std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim); };

    // the surfaces of the alveoli are traction free
    this->boundary_descriptor->neumann_bc.insert({BOUNDARY_ALVEOLUS, zero()});

    auto const add_dirichlet = [&](dealii::types::boundary_id const id,
                                   unsigned int const               direction,
                                   Function const &                 displacement)
    {
      std::vector<bool> mask(dim, false);
      mask[direction] = true;

      this->boundary_descriptor->dirichlet_bc.insert({id, displacement});
      this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert({id, zero()});
      this->boundary_descriptor->dirichlet_bc_component_mask.insert(
        {id, dealii::ComponentMask(mask)});
    };

    // the normal displacement of the box faces is prescribed, with tangential sliding
    for(unsigned int d = 0; d < dim; ++d)
    {
      add_dirichlet(BOUNDARY_BOX_LOW + d, d, zero());
      add_dirichlet(BOUNDARY_BOX_HIGH + d,
                    d,
                    std::make_shared<BoxFaceDisplacement<dim>>(d,
                                                               final_stretches[d],
                                                               box_high[d] - box_low[d]));
    }
  }

  void
  set_material_descriptor() final
  {
    // Singh et al. (2024), alveolar wall, Ogden N = 2, optimized for 30% TLC (Table 2), in Pa.
    auto ogden =
      std::make_shared<OgdenAlveolarTissueData<dim>>(MaterialType::OgdenAlveolarTissue);
    ogden->mu1          = 6.24;
    ogden->mu2          = 935.0;
    ogden->alpha1       = 16.714;
    ogden->alpha2       = 4.456;
    ogden->kappa        = 2.1e4; // ~10x shear modulus, nu ~ 0.45
    ogden->type_two_dim = Type2D::Undefined;

    // No surface tension, i.e., no surfactant boundaries. The material nevertheless requires
    // consistent parameters of the surfactant model (Wiechert et al. 2009).
    WiechertSurfactantData surfactant;
    surfactant.boundary_ids.clear();
    surfactant.equilibrium_time           = 1.0;
    surfactant.gamma_ref                  = 70.0;
    surfactant.gamma_eq                   = 22.0;
    surfactant.gamma_min                  = 2.0;
    surfactant.m_1                        = surfactant.gamma_ref - surfactant.gamma_eq;
    surfactant.m_2                        = 81.3;
    surfactant.relative_concentration_max = 1.0 + (surfactant.gamma_eq - surfactant.gamma_min) /
                                                    surfactant.m_2;
    surfactant.k_1         = 1.6e5;
    surfactant.k_2         = 0.016;
    surfactant.c           = 7.3e-6;
    ogden->surfactant_data = surfactant;

    this->material_descriptor->insert({MATERIAL_ID_TISSUE, ogden});
  }

  void
  set_field_functions() final
  {
    auto const zero = [&]() { return std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim); };

    this->field_functions->right_hand_side      = zero();
    this->field_functions->initial_displacement = zero();
    this->field_functions->initial_velocity     = zero();
  }

  std::shared_ptr<PostProcessor<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = 0.0;
    pp_data.output_data.time_control_data.trigger_interval = output_interval;
    pp_data.output_data.directory          = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename           = this->output_parameters.filename;
    pp_data.output_data.write_higher_order = true;
    pp_data.output_data.degree             = this->param.degree;

    if(this->output_parameters.write)
      create_directories(this->output_parameters.directory, this->mpi_comm);

    double box_volume = 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      box_volume *= box_high[d] - box_low[d];

    return std::make_shared<PostProcessorTissue<dim, Number>>(
      pp_data,
      this->mpi_comm,
      this->output_parameters.write,
      this->output_parameters.directory + this->output_parameters.filename +
        "_macroscopic_quantities.txt",
      box_volume,
      final_stretches);
  }
};
} // namespace Structure
} // namespace ExaDG

#include <exadg/structure/user_interface/implement_get_application.h>

#endif
