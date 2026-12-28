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
#include <deal.II/base/function.h>
#include <deal.II/base/tensor_function.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/structure/material/library/alveolar_tissue.h>
#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/utilities/create_directories.h>

/*
 * Stretching of a sample of alveolar tissue (external tetrahedral mesh, e.g., segmented from
 * images) with a hyperelastic Ogden material.
 *
 * The mesh is a box cut out of the tissue with flat faces normal to the coordinate axes. The box is
 * stretched by prescribed macroscopic stretches: the box faces remain flat, and the material slides
 * tangentially on them. The air pressure in the alveoli is zero. Units: mm, g, s, i.e., stresses in
 * Pa and surface tension in mN/m.
 *
 * - SurfaceTension = None: quasi-static stretching from the stress-free state to FinalStretches.
 *
 * - SurfaceTension = Constant or Wiechert (surfactant): time-dependent problem without inertia.
 *   During the ramp, the box is stretched to FinalStretches (reached one time step before the end
 *   of the ramp and held), while the surface tension increases from zero to its constant value or
 *   its equilibrium value. Afterwards, the surfactant kinetics are active (Wiechert), and the
 *   volume of the box oscillates (breathing) between the volume J_0 at the end of the ramp and the
 *   larger volume J_0 (1 + a), J(t) = J_0 (1 + a (1 - cos(2 pi (t - t_ramp) / T)) / 2).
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
} // namespace

// Prescribed macroscopic deformation of the box. For quasi-static problems, the time is the load
// factor in [0, 1].
template<int dim>
struct Loading
{
  std::vector<double> final_stretches;

  bool   breathing           = false; // false: linear increase over [0, 1]
  double stretch_ramp_time   = 1.0;   // end of the stretch ramp
  double breathing_start     = 1.0;
  double breathing_period    = 1.0;
  double breathing_amplitude = 0.0; // maximum increase of the volume relative to the ramp

  dealii::Tensor<2, dim>
  deformation_gradient(double const time) const
  {
    double const ramp = std::min(time / stretch_ramp_time, 1.0);

    double volume_ratio = 1.0;
    if(breathing and time > breathing_start)
      volume_ratio +=
        0.5 * breathing_amplitude *
        (1.0 - std::cos(2.0 * dealii::numbers::PI * (time - breathing_start) / breathing_period));

    dealii::Tensor<2, dim> F;
    for(unsigned int d = 0; d < dim; ++d)
      F[d][d] = (1.0 + ramp * (final_stretches[d] - 1.0)) * std::pow(volume_ratio, 1.0 / dim);

    return F;
  }
};

// Macroscopic displacement gradient H(t) = F(t) - I.
template<int dim>
class MacroscopicDisplacementGradient : public dealii::TensorFunction<2, dim>
{
public:
  MacroscopicDisplacementGradient(Loading<dim> const & loading)
    : dealii::TensorFunction<2, dim>(0.0), loading(loading)
  {
  }

  dealii::Tensor<2, dim>
  value(dealii::Point<dim> const & p) const final
  {
    (void)p;

    return loading.deformation_gradient(this->get_time()) -
           dealii::Tensor<2, dim>(dealii::unit_symmetric_tensor<dim>());
  }

private:
  Loading<dim> const loading;
};

/*
 * Computes the macroscopic first Piola-Kirchhoff stress, i.e., the average over the box with the
 * reference volume V_0 including the air and the surface tension,
 * P_macro = 1/V_0 (int_{solid} P dV + int_{Gamma} P_gamma dA). The columns of the output file are
 * the same as those of the application alveolar_hex.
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
                      dealii::Point<dim> const &     box_low,
                      double const                   box_volume,
                      Loading<dim> const &           loading)
    : Base(pp_data, mpi_comm),
      mpi_comm(mpi_comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      write_file(write_file and dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      filename(filename),
      output_interval(pp_data.output_data.time_control_data.trigger_interval),
      box_low(box_low),
      box_volume(box_volume),
      loading(loading),
      next_output(0.0),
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
           << " (units: mm, g, s; stress in Pa, surface tension in mN/m)." << std::endl
           << "# Columns: time (load factor if quasi-static), alveolar pressure (zero), "
           << "macroscopic deformation gradient F_ij (row-major), macroscopic first "
           << "Piola-Kirchhoff stress P_ij (row-major), reference and current solid volume, "
           << "current air volume, current porosity, reference and current alveolar surface "
           << "area, mean surface tension." << std::endl;
    }
  }

  void
  do_postprocessing(VectorType const &     solution,
                    double const           time,
                    types::time_step const time_step_number) final
  {
    AssertThrow(pde_operator != nullptr, dealii::ExcMessage("Call setup() first."));

    // For quasi-static problems, the postprocessor is called without time step number, i.e., the
    // output interval has to be considered here.
    if(Utilities::is_unsteady_timestep(time_step_number) or time > next_output - 1.e-10)
    {
      while(next_output < time + 1.e-10)
        next_output += output_interval;

      write_output(solution, time, time_step_number);
    }

    HomogenizationIntegrals<dim> const integrals =
      pde_operator->compute_homogenization_integrals(solution, time, {BOUNDARY_ALVEOLUS});

    dealii::Tensor<2, dim> const P =
      (integrals.first_piola_kirchhoff_stress + integrals.surface_tension_stress) / box_volume;
    dealii::Tensor<2, dim> const F = loading.deformation_gradient(time);

    double const volume_current     = dealii::determinant(F) * box_volume;
    double const air_volume_current = volume_current - integrals.volume_current;
    double const surface_tension =
      integrals.surfactant_area_current > 0.0 ?
        integrals.surface_tension_area / integrals.surfactant_area_current :
        0.0;

    pcout << std::endl
          << "Macroscopic quantities (time or load factor = " << std::scientific
          << std::setprecision(4) << time << "):" << std::endl
          << "  Volume ratio J:                            " << dealii::determinant(F) << std::endl
          << "  Mean surface tension (mN/m):               " << surface_tension << std::endl
          << "  First Piola-Kirchhoff stress P (diagonal): ";
    for(unsigned int d = 0; d < dim; ++d)
      pcout << " " << std::setprecision(6) << P[d][d];
    pcout << std::endl;

    if(write_file)
    {
      std::ofstream file(filename, std::ios::app);
      file << std::scientific << std::setprecision(10) << time << " " << 0.0;
      for(unsigned int i = 0; i < dim; ++i)
        for(unsigned int j = 0; j < dim; ++j)
          file << " " << F[i][j];
      for(unsigned int i = 0; i < dim; ++i)
        for(unsigned int j = 0; j < dim; ++j)
          file << " " << P[i][j];
      file << " " << integrals.volume_reference << " " << integrals.volume_current << " "
           << air_volume_current << " " << air_volume_current / volume_current << " "
           << integrals.area_reference << " " << integrals.area_current << " " << surface_tension
           << std::endl;
    }
  }

private:
  // The solution is the fluctuation w of the displacement u = H (X - X_low) + w, where X_low is the
  // low corner of the box.
  void
  write_output(VectorType const &     solution,
               double const           time,
               types::time_step const time_step_number)
  {
    VectorType displacement;
    pde_operator->compute_total_displacement(displacement, solution, time); // H X + w

    dealii::Tensor<2, dim> const H = loading.deformation_gradient(time) -
                                     dealii::Tensor<2, dim>(dealii::unit_symmetric_tensor<dim>());
    dealii::Tensor<1, dim> const translation = -(H * box_low);

    std::vector<Number> values(dim);
    for(unsigned int d = 0; d < dim; ++d)
      values[d] = translation[d];

    VectorType offset;
    pde_operator->initialize_dof_vector(offset);
    dealii::VectorTools::interpolate(pde_operator->get_mapping(),
                                     pde_operator->get_dof_handler(),
                                     dealii::Functions::ConstantFunction<dim, Number>(values),
                                     offset);
    displacement.zero_out_ghost_values();
    displacement += offset;
    displacement.update_ghost_values();

    Base::do_postprocessing(displacement, time, time_step_number);
  }

  MPI_Comm const             mpi_comm;
  dealii::ConditionalOStream pcout;

  bool const               write_file;
  std::string const        filename;
  double const             output_interval;
  dealii::Point<dim> const box_low;
  double const             box_volume;
  Loading<dim> const       loading;

  double next_output;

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
                        "Macroscopic stretches of the box in x, y, z at the end of the loading "
                        "(SurfaceTension = None) or of the ramp, i.e., the smallest volume of "
                        "the breathing cycles (otherwise).");
      prm.add_parameter("LoadIncrement",
                        load_increment,
                        "SurfaceTension = None: load factor increment per load step, in (0, 1]. "
                        "It is halved if a load step can not be solved.");
      prm.add_parameter("BulkModulus",
                        bulk_modulus,
                        "Bulk modulus of the alveolar walls in Pa. With their shear modulus of "
                        "2135 Pa, 2.1e4, 1.0605e5, and 1.0668e6 correspond to a Poisson's ratio of "
                        "0.45, 0.49, and 0.499.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("SurfaceTension",
                        surface_tension,
                        "Surface tension on the alveolar surfaces: None, Constant "
                        "(SurfaceTensionValue), or Wiechert (adsorption-limited surfactant).");
      prm.add_parameter("SurfaceTensionValue",
                        surface_tension_value,
                        "SurfaceTension = Constant: surface tension in mN/m.");
      prm.add_parameter("SurfactantScaling",
                        surfactant_scaling,
                        "SurfaceTension = Wiechert: factor in (0, 1] for all surface tensions of "
                        "the surfactant model (1: 70, 22, and 2 mN/m for water, equilibrium, and "
                        "minimum). The kinetics are not scaled.");
      prm.add_parameter("RampTimeSteps",
                        ramp_time_steps,
                        "With surface tension: number of time steps of the ramp, in which the "
                        "stretches and the surface tension increase.");
      prm.add_parameter("BreathingAmplitude",
                        breathing_amplitude,
                        "With surface tension: maximum increase of the box volume during a cycle "
                        "relative to the volume at the end of the ramp, which is the smallest "
                        "volume of the cycle.");
      prm.add_parameter("BreathingPeriod", breathing_period, "With surface tension: period (s).");
      prm.add_parameter("BreathingCycles",
                        breathing_cycles,
                        "With surface tension: number of cycles after the ramp (0: ramp only).");
      prm.add_parameter("TimeStepsPerCycle",
                        time_steps_per_cycle,
                        "With surface tension: time steps per cycle. This also defines the time "
                        "step size during the ramp. A time step is halved if it can not be "
                        "solved.");
      prm.add_parameter("TangentPredictor",
                        use_tangent_predictor,
                        "With surface tension: initial guess of the Newton solver from the problem "
                        "linearized at the last time step instead of a uniform stretch of the last "
                        "solution. For nearly incompressible walls.");
      prm.add_parameter("OutputInterval",
                        output_interval,
                        "Interval of the vtu output: load factor (SurfaceTension = None) or time "
                        "in s (otherwise).");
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
  enum class SurfaceTensionType
  {
    None,
    Constant,
    Wiechert
  };

  double mesh_scale = 1.0;

  std::vector<double> final_stretches;

  double load_increment  = 0.025;
  double output_interval = 0.25;

  double bulk_modulus          = 2.1e4; // Pa
  bool   use_tangent_predictor = false;

  SurfaceTensionType surface_tension       = SurfaceTensionType::None;
  double             surface_tension_value = 22.0;
  double             surfactant_scaling    = 1.0;
  unsigned int       ramp_time_steps       = 40;
  double             breathing_amplitude   = 0.15;
  double             breathing_period      = 4.0;
  unsigned int       breathing_cycles      = 2;
  unsigned int       time_steps_per_cycle  = 32;

  double       linear_solver_relative_tolerance              = 1.e-3;
  unsigned int linear_solver_max_iterations                  = 2000;
  unsigned int update_preconditioner_every_newton_iterations = 100;

  // the box is the bounding box of the mesh, see create_grid()
  dealii::Point<dim> box_low;
  dealii::Point<dim> box_high;

  double
  get_time_step_size() const
  {
    return breathing_period / time_steps_per_cycle;
  }

  double
  get_ramp_time() const
  {
    return ramp_time_steps * get_time_step_size();
  }

  Loading<dim>
  get_loading() const
  {
    Loading<dim> loading;
    loading.final_stretches = final_stretches;

    if(surface_tension != SurfaceTensionType::None)
    {
      loading.breathing           = true;
      loading.stretch_ramp_time   = get_ramp_time() - get_time_step_size();
      loading.breathing_start     = get_ramp_time();
      loading.breathing_period    = breathing_period;
      loading.breathing_amplitude = breathing_amplitude;
    }

    return loading;
  }

  void
  set_parameters() final
  {
    AssertThrow(final_stretches.size() == dim and
                  *std::min_element(final_stretches.begin(), final_stretches.end()) > 0.0,
                dealii::ExcMessage("FinalStretches needs dim positive entries."));
    AssertThrow(surface_tension == SurfaceTensionType::None or
                  (ramp_time_steps >= 2 and time_steps_per_cycle >= 1 and breathing_period > 0.0 and
                   breathing_amplitude >= 0.0),
                dealii::ExcMessage("Invalid parameters of the ramp or of the breathing cycles."));
    AssertThrow(surfactant_scaling > 0.0 and surfactant_scaling <= 1.0,
                dealii::ExcMessage("SurfactantScaling has to be in (0, 1]."));

    bool const quasi_static = surface_tension == SurfaceTensionType::None;

    // MATHEMATICAL MODEL
    // The surfactant kinetics evolve in time, but the inertia of the tissue is neglected.
    this->param.problem_type      = quasi_static ? ProblemType::QuasiStatic : ProblemType::Unsteady;
    this->param.density           = 1.0e-12;
    this->param.body_force        = false;
    this->param.large_deformation = true;
    this->param.pull_back_body_force = false;
    this->param.pull_back_traction   = false;
    this->param.cache_level          = 1;

    // TEMPORAL DISCRETIZATION
    this->param.load_increment              = load_increment;
    this->param.postprocess_every_load_step = true;

    this->param.start_time      = 0.0;
    this->param.end_time        = get_ramp_time() + breathing_cycles * breathing_period;
    this->param.time_step_size  = get_time_step_size();
    this->param.gen_alpha_type  = GenAlphaType::GenAlpha;
    this->param.spectral_radius = 0.0; // = implicit Euler
    this->param.reduce_time_step_on_solver_failure   = true;
    this->param.max_time_step_reductions             = 10;
    this->param.use_tangent_predictor                = use_tangent_predictor;
    this->param.solver_info_data.interval_time_steps = 1;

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
    // The consistent tangent of the surface tension is not symmetric positive definite.
    this->param.solver = quasi_static ? Solver::CG : Solver::FGMRES;
    // The absolute tolerance has to be well below the one of the Newton solver. Otherwise, the
    // linear solver stops without a sufficient reduction if the Newton residual is only slightly
    // above its tolerance, and the line search of the Newton solver fails.
    this->param.solver_data =
      SolverData(linear_solver_max_iterations, 1.e-12, linear_solver_relative_tolerance, 100);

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
    amg_data.ml_data.n_cycles              = quasi_static ? 2 : 1;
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
    auto const zero = [&]() { return std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim); };

    // The displacement is decomposed as u = H(t) X + w. The solution is w, so that every load or
    // time step starts from a homogeneously stretched state of the previous solution.
    this->boundary_descriptor->macroscopic_displacement_gradient =
      std::make_shared<MacroscopicDisplacementGradient<dim>>(get_loading());

    // no air pressure
    this->boundary_descriptor->neumann_bc.insert({BOUNDARY_ALVEOLUS, zero()});

    // The normal component of w is zero on the box faces, with tangential sliding.
    for(unsigned int d = 0; d < dim; ++d)
    {
      std::vector<bool> mask(dim, false);
      mask[d] = true;

      for(dealii::types::boundary_id const id : {BOUNDARY_BOX_LOW + d, BOUNDARY_BOX_HIGH + d})
      {
        this->boundary_descriptor->dirichlet_bc.insert({id, zero()});
        this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert({id, zero()});
        this->boundary_descriptor->dirichlet_bc_component_mask.insert(
          {id, dealii::ComponentMask(mask)});
      }
    }
  }

  WiechertSurfactantData
  get_surfactant_data() const
  {
    WiechertSurfactantData data;

    if(surface_tension != SurfaceTensionType::None)
      data.boundary_ids = {BOUNDARY_ALVEOLUS};
    data.equilibrium_time   = get_ramp_time();
    data.consistent_tangent = true;

    if(surface_tension == SurfaceTensionType::Constant)
    {
      // no adsorption and flat isotherm, with a negligible slope m_2 of the second isotherm
      data.gamma_ref                  = surface_tension_value;
      data.gamma_eq                   = surface_tension_value;
      data.m_1                        = 0.0;
      data.m_2                        = 1.0e-9 * surface_tension_value;
      data.relative_concentration_max = 2.0;
      data.gamma_min                  = data.gamma_eq - data.m_2;
      data.k_1                        = 0.0;
      data.k_2                        = 0.0;
      data.c                          = 0.0;
    }
    else
    {
      // Otis 1994 / Denny & Schroter 2000 isotherm, Wiechert et al. 2009. For SurfaceTension =
      // None, these values only have to be valid, as there are no surfactant boundaries.
      data.gamma_ref = surfactant_scaling * 70.0;      // mN/m (water)
      data.gamma_eq  = surfactant_scaling * 22.2;      // mN/m (Otis)
      data.gamma_min = surfactant_scaling * 2.0;       // mN/m
      data.m_1       = data.gamma_ref - data.gamma_eq; // mN/m
      data.m_2       = surfactant_scaling * 81.3;      // mN/m
      data.relative_concentration_max = 1.0 + (data.gamma_eq - data.gamma_min) / data.m_2;
      data.k_1                        = 1.6e5;  // mm^3 / mg / s
      data.k_2                        = 0.016;  // 1 / s
      data.c                          = 7.3e-6; // mg / mm^3
    }

    return data;
  }

  void
  set_material_descriptor() final
  {
    // Singh et al. (2024), alveolar wall, Ogden N = 2, optimized for 30% TLC (Table 2), in Pa.
    auto ogden = std::make_shared<OgdenAlveolarTissueData<dim>>(MaterialType::OgdenAlveolarTissue);
    ogden->mu1             = 6.24;
    ogden->mu2             = 935.0;
    ogden->alpha1          = 16.714;
    ogden->alpha2          = 4.456;
    ogden->kappa           = bulk_modulus;
    ogden->type_two_dim    = Type2D::Undefined;
    ogden->surfactant_data = get_surfactant_data();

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
      box_low,
      box_volume,
      get_loading());
  }
};
} // namespace Structure
} // namespace ExaDG

#include <exadg/structure/user_interface/implement_get_application.h>

#endif
