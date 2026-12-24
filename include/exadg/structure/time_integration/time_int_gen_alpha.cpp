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

// deal.II
#include <deal.II/lac/solver_control.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/newton/newton_solver.h>
#include <exadg/structure/postprocessor/postprocessor_base.h>
#include <exadg/structure/spatial_discretization/interface.h>
#include <exadg/structure/time_integration/time_int_gen_alpha.h>
#include <exadg/structure/user_interface/parameters.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
TimeIntGenAlpha<dim, Number>::TimeIntGenAlpha(
  std::shared_ptr<Interface::Operator<Number>> operator_,
  std::shared_ptr<PostProcessorBase<Number>>   postprocessor_,
  Parameters const &                           param_,
  MPI_Comm const &                             mpi_comm_,
  bool const                                   is_test_)
  : TimeIntGenAlphaBase<Number>(param_.start_time,
                                param_.end_time,
                                param_.max_number_of_time_steps,
                                param_.spectral_radius,
                                param_.gen_alpha_type,
                                param_.restart_data,
                                mpi_comm_,
                                is_test_),
    pde_operator(operator_),
    postprocessor(postprocessor_),
    refine_steps_time(param_.n_refine_time),
    param(param_),
    time_step_nominal(param_.time_step_size / std::pow(2.0, refine_steps_time)),
    n_time_step_reductions(0),
    time_nominal_step_end(0.0),
    time_step_size_changed(false),
    mpi_comm(mpi_comm_),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_) == 0),
    use_extrapolation(true),
    store_solution(false),
    iterations({0, {0, 0}})
{
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::setup(bool const do_restart)
{
  this->pcout << std::endl << "Setup elasticity time integrator ..." << std::endl << std::flush;

  // allocate vectors
  pde_operator->initialize_dof_vector(displacement_n);
  pde_operator->initialize_dof_vector(displacement_np);

  pde_operator->initialize_dof_vector(velocity_n);
  pde_operator->initialize_dof_vector(velocity_np);

  pde_operator->initialize_dof_vector(acceleration_n);
  pde_operator->initialize_dof_vector(acceleration_np);

  // initialize solution and time step size
  if(do_restart)
  {
    // The solution vectors, the time step size, etc. have to be read from
    // restart files.
    this->read_restart();
  }
  else
  {
    this->set_current_time_step_size(time_step_nominal);

    pde_operator->prescribe_initial_displacement(displacement_n, this->get_time());
    pde_operator->prescribe_initial_velocity(velocity_n, this->get_time());
  }

  this->pcout << std::endl << "... done!" << std::endl;
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::compute_initial_acceleration(bool const do_restart)
{
  if(not(do_restart))
  {
    // solve momentum equation to obtain initial acceleration
    pde_operator->compute_initial_acceleration(acceleration_n, displacement_n, this->get_time());
  }
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::advance_one_timestep_partitioned_solve(bool const use_extrapolation)
{
  AssertThrow(not param.reduce_time_step_on_solver_failure,
              dealii::ExcMessage("reduce_time_step_on_solver_failure is not supported for "
                                 "partitioned coupling, where the time step size is dictated "
                                 "by the coupled solver."));

  this->use_extrapolation = use_extrapolation;
  this->store_solution    = true;

  this->advance_one_timestep_solve();
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::do_timestep_solve()
{
  bool const update_preconditioner =
    this->param.update_preconditioner and
    ((this->time_step_number - 1) % this->param.update_preconditioner_every_time_steps == 0);

  // Since solve_timestep() does not modify the vectors at time t_n, a time step for which the
  // solver failed can be repeated with half the time step size.
  bool update_materials = true;
  while(true)
  {
    std::string error_message;
    try
    {
      solve_timestep(update_preconditioner or time_step_size_changed, update_materials);
      break;
    }
    catch(dealii::SolverControl::NoConvergence const & exc)
    {
      if(not param.reduce_time_step_on_solver_failure)
        throw;
      std::ostringstream message;
      message << "Linear solver did not converge within " << exc.last_step
              << " iterations (last residual = " << std::scientific << std::setprecision(4)
              << exc.last_residual << ").";
      error_message = message.str();
    }
    catch(Newton::NewtonExceptionMaxIterations const & exc)
    {
      if(not param.reduce_time_step_on_solver_failure)
        throw;
      error_message = exc.what();
    }
    catch(Newton::NewtonExceptionMaxIterationsLinesearch const & exc)
    {
      if(not param.reduce_time_step_on_solver_failure)
        throw;
      error_message = exc.what();
    }
    catch(Newton::NewtonExceptionInvalidInitialGuess const & exc)
    {
      if(not param.reduce_time_step_on_solver_failure)
        throw;
      error_message = exc.what();
    }

    AssertThrow(n_time_step_reductions < param.max_time_step_reductions,
                dealii::ExcMessage("Could not solve the current time step even after reducing "
                                   "the time step size " +
                                   std::to_string(n_time_step_reductions) +
                                   " times. Last error: " + error_message));

    // remember the end of the original time step, which is subsequently covered by smaller steps
    if(n_time_step_reductions == 0)
      time_nominal_step_end = this->get_next_time();

    ++n_time_step_reductions;
    this->set_current_time_step_size(0.5 * this->get_time_step_size());
    time_step_size_changed = true;

    // The history variables of the materials have already been updated with the solution at t_n
    // in the first attempt.
    update_materials = false;

    pcout << std::scientific << std::setprecision(5) << std::endl
          << "  Solver failure: " << error_message << std::endl
          << "  Reduce time step size to " << this->get_time_step_size()
          << " and repeat time step t = " << this->get_time()
          << " -> t + dt = " << this->get_next_time() << "." << std::endl
          << std::flush;
  }

  time_step_size_changed = false;

  // compute vectors at time t_{n+1}
  dealii::Timer timer;
  timer.restart();

  if(this->store_solution)
    displacement_last_iter = displacement_np;

  this->update_displacement(displacement_np, displacement_n);
  this->update_velocity(velocity_np, displacement_np, displacement_n, velocity_n, acceleration_n);
  this->update_acceleration(
    acceleration_np, displacement_np, displacement_n, velocity_n, acceleration_n);

  this->timer_tree->insert({"Timeloop", "Update vectors"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::solve_timestep(bool const update_preconditioner,
                                             bool const update_materials)
{
  // compute right-hand side in case of linear problems or "constant vector"
  // in case of nonlinear problems
  dealii::Timer timer;
  timer.restart();

  // compute const_vector
  VectorType const_vector, rhs;
  const_vector.reinit(displacement_n);
  rhs.reinit(displacement_n);
  this->compute_const_vector_acceleration_remainder(rhs,
                                                    displacement_n,
                                                    velocity_n,
                                                    acceleration_n);
  pde_operator->evaluate_mass_operator(const_vector, rhs);

  // add contribution from damping operator
  this->compute_const_vector_velocity_remainder(rhs, displacement_n, velocity_n, acceleration_n);
  pde_operator->apply_add_damping_operator(const_vector, rhs);

  if(param.large_deformation == false) // linear case
  {
    // calculate right-hand side vector
    pde_operator->rhs(rhs, this->get_mid_time());
    // shift const_vector to right-hand side
    rhs.add(-1.0, const_vector);
  }

  this->timer_tree->insert({"Timeloop", "Compute rhs"}, timer.wall_time());

  // solve system of equations for displacement d_{n+1-alpha_f}
  timer.restart();

  // initial guess
  if(use_extrapolation)
  {
    displacement_np = displacement_n;

    // Use the difference quotient instead of the velocity, which is inaccurate for problems without
    // inertia in the first time steps and after sudden changes of the loading rate.
    if(param.extrapolate_initial_guess and not param.use_tangent_predictor and
       displacement_rate.size() > 0)
      displacement_np.add(this->get_time_step_size(), displacement_rate);
  }
  else
    displacement_np = displacement_last_iter;

  if(param.large_deformation) // nonlinear case
  {
    auto const iter = pde_operator->solve_nonlinear(displacement_np,
                                                    const_vector,
                                                    this->get_scaling_factor_acceleration(),
                                                    this->get_scaling_factor_velocity(),
                                                    this->get_mid_time(),
                                                    this->get_time_step_size(),
                                                    update_preconditioner,
                                                    update_materials ? &displacement_n : nullptr);

    iterations.first += 1;
    std::get<0>(iterations.second) += std::get<0>(iter);
    std::get<1>(iterations.second) += std::get<1>(iter);

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve nonlinear elasticity problem:";
      print_solver_info_nonlinear(pcout, std::get<0>(iter), std::get<1>(iter), timer.wall_time());
    }
  }
  else // linear case
  {
    // solve linear system of equations
    unsigned int const iter = pde_operator->solve_linear(displacement_np,
                                                         rhs,
                                                         this->get_scaling_factor_acceleration(),
                                                         this->get_scaling_factor_velocity(),
                                                         this->get_mid_time(),
                                                         update_preconditioner);

    iterations.first += 1;
    std::get<1>(iterations.second) += iter;

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve linear elasticity problem:";
      print_solver_info_linear(pcout, iter, timer.wall_time());
    }
  }

  this->timer_tree->insert({"Timeloop", "Solve"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::update_time_step_size()
{
  if(n_time_step_reductions == 0)
    return;

  // The remaining time is (up to round-off errors) a multiple of the current time step size.
  double const remaining_time = time_nominal_step_end - this->get_time();
  if(remaining_time < 0.5 * this->get_time_step_size())
  {
    // the original time step is completed, continue with the nominal time step size
    n_time_step_reductions = 0;
    this->set_current_time_step_size(time_step_nominal);
    time_step_size_changed = true;
  }
  else
  {
    this->set_current_time_step_size(std::min(this->get_time_step_size(), remaining_time));
  }
}

template<int dim, typename Number>
typename TimeIntGenAlpha<dim, Number>::VectorType const &
TimeIntGenAlpha<dim, Number>::get_displacement_np()
{
  return displacement_np;
}

template<int dim, typename Number>
typename TimeIntGenAlpha<dim, Number>::VectorType const &
TimeIntGenAlpha<dim, Number>::get_displacement_n()
{
  return displacement_n;
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::extrapolate_displacement_to_np(VectorType & displacement)
{
  // D_np = D_n + dt * V_n
  displacement = displacement_n;
  displacement.add(this->get_time_step_size(), velocity_n);
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::extrapolate_velocity_to_np(VectorType & velocity)
{
  // use old velocity solution as guess for velocity_np
  velocity = velocity_n;
}

template<int dim, typename Number>
typename TimeIntGenAlpha<dim, Number>::VectorType const &
TimeIntGenAlpha<dim, Number>::get_velocity_n()
{
  return velocity_n;
}

template<int dim, typename Number>
typename TimeIntGenAlpha<dim, Number>::VectorType const &
TimeIntGenAlpha<dim, Number>::get_velocity_np()
{
  return velocity_np;
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::set_displacement(VectorType const & displacement)
{
  displacement_np = displacement;

  // velocity_np, acceleration_np depend on displacement_np, so we need to
  // update these vectors as well
  this->update_velocity(velocity_np, displacement_np, displacement_n, velocity_n, acceleration_n);
  this->update_acceleration(
    acceleration_np, displacement_np, displacement_n, velocity_n, acceleration_n);
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::prepare_vectors_for_next_timestep()
{
  displacement_n.swap(displacement_np);
  velocity_n.swap(velocity_np);
  acceleration_n.swap(acceleration_np);

  if(param.extrapolate_initial_guess)
  {
    displacement_rate = displacement_n;
    displacement_rate.add(-1.0, displacement_np);
    displacement_rate *= 1.0 / this->get_time_step_size();
  }
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::do_write_restart(std::string const & filename) const
{
  (void)filename;
  AssertThrow(false, dealii::ExcMessage("Restart has not been implemented for Structure."));
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::do_read_restart(std::ifstream & in)
{
  (void)in;
  AssertThrow(false, dealii::ExcMessage("Restart has not been implemented for Structure."));
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::postprocessing() const
{
  dealii::Timer timer;
  timer.restart();

  postprocessor->do_postprocessing(displacement_n, this->get_time(), this->get_time_step_number());

  this->timer_tree->insert({"Timeloop", "Postprocessing"}, timer.wall_time());
}

template<int dim, typename Number>
bool
TimeIntGenAlpha<dim, Number>::print_solver_info() const
{
  return param.solver_info_data.write(this->global_timer.wall_time(),
                                      this->time - this->start_time,
                                      this->time_step_number);
}

template<int dim, typename Number>
void
TimeIntGenAlpha<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(param.large_deformation)
  {
    names = {"Nonlinear iterations",
             "Linear iterations (accumulated)",
             "Linear iterations (per nonlinear it.)"};

    iterations_avg.resize(3);
    iterations_avg[0] =
      (double)std::get<0>(iterations.second) / std::max(1., (double)iterations.first);
    iterations_avg[1] =
      (double)std::get<1>(iterations.second) / std::max(1., (double)iterations.first);
    if(iterations_avg[0] > std::numeric_limits<double>::min())
      iterations_avg[2] = iterations_avg[1] / iterations_avg[0];
    else
      iterations_avg[2] = iterations_avg[1];
  }
  else // linear
  {
    names = {"Linear iterations"};
    iterations_avg.resize(1);
    iterations_avg[0] =
      (double)std::get<1>(iterations.second) / std::max(1., (double)iterations.first);
  }

  print_list_of_iterations(pcout, names, iterations_avg);
}

template class TimeIntGenAlpha<2, float>;
template class TimeIntGenAlpha<3, float>;

template class TimeIntGenAlpha<2, double>;
template class TimeIntGenAlpha<3, double>;

} // namespace Structure
} // namespace ExaDG
