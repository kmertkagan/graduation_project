%MAIN Run both benchmark scenarios and write the Turkish presentation output.
%
%   Usage (from the matlab directory):
%
%       run('main.m')
%
%   The script builds the same optimizer hyperparameters as the Python
%   reference implementation, runs the quadratic and Rosenbrock benchmarks,
%   prints their summary tables and stores six PNG files in matlab/outputs:
%
%       kuadratik_3d.png
%       kuadratik_yorunge.png
%       kuadratik_yakinsama.png
%       rosenbrock_3d.png
%       rosenbrock_yorunge.png
%       rosenbrock_yakinsama.png
%
%   The script can be started from any folder with run('matlab/main.m');
%   the script folder is added to the path automatically.
%
%   See also use_cases.BenchmarkController,
%   interface_adapters.ConsoleReporter,
%   interface_adapters.PlotVisualizer.

scriptDirectory = fileparts(mfilename('fullpath'));
if isempty(scriptDirectory)
    scriptDirectory = pwd;
end
addpath(scriptDirectory);

outputDirectory = fullfile(scriptDirectory, 'outputs');
if exist(outputDirectory, 'dir') ~= 7
    mkdir(outputDirectory);
end

reporter = interface_adapters.ConsoleReporter();
visualizer = interface_adapters.PlotVisualizer(200);

runCase(domain.QuadraticLoss(), [-1.5; 1.5], quadraticFactories(), ...
    'kuadratik', [-2.5, 4.5], [-2.5, 4.5], [], ...
    outputDirectory, reporter, visualizer);

runCase(domain.RosenbrockLoss(), [-1.5; 1.5], rosenbrockFactories(), ...
    'rosenbrock', [-1.8, 1.8], [-0.8, 2.6], [0.0, 200.0], ...
    outputDirectory, reporter, visualizer);

fprintf('\nTüm grafikler ''%s'' dizinine kaydedildi.\n', outputDirectory);


function factories = quadraticFactories()
%QUADRATICFACTORIES Optimizer factories for the convex quadratic landscape.

tolerance = 1e-8;
factories = { ...
    @(loss) use_cases.GradientDescent(loss, 0.1, 1000, tolerance), ...
    @(loss) use_cases.Adam( ...
        loss, 0.05, 0.9, 0.999, 1e-8, 1000, tolerance), ...
    @(loss) use_cases.NewtonRaphson(loss, 1.0, 100, tolerance)};
end


function factories = rosenbrockFactories()
%ROSENBROCKFACTORIES Optimizer factories for the Rosenbrock landscape.

tolerance = 1e-8;
factories = { ...
    @(loss) use_cases.GradientDescent(loss, 2e-3, 5000, tolerance), ...
    @(loss) use_cases.Adam( ...
        loss, 0.05, 0.9, 0.999, 1e-8, 5000, tolerance), ...
    @(loss) use_cases.NewtonRaphson(loss, 1.0, 100, tolerance)};
end


function runCase(lossFunction, initialParameters, factories, fileStem, ...
        xLimits, yLimits, zLimits, outputDirectory, reporter, visualizer)
%RUNCASE Run one benchmark and write its console and figure artifacts.

controller = use_cases.BenchmarkController(lossFunction, factories);
benchmark = controller.run(initialParameters);

reporter.printBenchmark(benchmark);

surfacePath = fullfile(outputDirectory, [fileStem '_3d.png']);
trajectoryPath = fullfile(outputDirectory, [fileStem '_yorunge.png']);
convergencePath = fullfile(outputDirectory, [fileStem '_yakinsama.png']);

visualizer.plotLossSurface(benchmark.LossFunction, surfacePath, ...
    xLimits, yLimits, zLimits);
visualizer.plotTrajectories(benchmark, trajectoryPath, xLimits, yLimits);
visualizer.plotConvergenceCurves(benchmark, convergencePath);

fprintf('3B kayıp yüzeyi kaydedildi: %s\n', surfacePath);
fprintf('Yörünge grafiği kaydedildi: %s\n', trajectoryPath);
fprintf('Yakınsama eğrisi kaydedildi: %s\n', convergencePath);
end
