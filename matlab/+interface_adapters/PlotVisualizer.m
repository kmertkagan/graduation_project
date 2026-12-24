classdef PlotVisualizer
    %PLOTVISUALIZER Render loss surfaces and trajectory plots to PNG files.
    %
    %   The adapter is headless by design: every figure is created with
    %   Visible = 'off', rendered with PRINT and closed again, so the plots can
    %   be generated on a machine without a display. Three artifact types are
    %   produced for each landscape:
    %
    %     * a three-dimensional loss surface,
    %     * a filled contour map with the optimizer trajectories on top,
    %     * semi-logarithmic convergence curves for every optimizer run.
    %
    %   Optimizer colors are fixed across both figures (Gradient Descent is
    %   red, Adam is blue, Newton-Raphson is green) and the analytically known
    %   minimum is marked with a yellow cross.
    %
    %   Example
    %   -------
    %       visualizer = interface_adapters.PlotVisualizer(200);
    %       visualizer.plotLossSurface(loss, 'outputs/yuzey.png', ...
    %           [-2.5, 4.5], [-2.5, 4.5], []);
    %       visualizer.plotTrajectories(benchmark, ...
    %           'outputs/yorunge.png', [-2.5, 4.5], [-2.5, 4.5]);
    %       visualizer.plotConvergenceCurves(benchmark, ...
    %           'outputs/yakinsama.png');
    %
    %   See also interface_adapters.Labels, use_cases.BenchmarkResult.

    properties (SetAccess = private)
        Dpi     % Output resolution passed to PRINT as -r<Dpi>
    end

    methods
        function obj = PlotVisualizer(dpi)
            %PLOTVISUALIZER Build a visualizer with the given output DPI.

            if nargin < 1 || isempty(dpi)
                dpi = 200;
            end

            if ~isnumeric(dpi) && ~islogical(dpi)
                error("PlotVisualizer:InvalidDpi", ...
                    "dpi must be a positive integer.");
            end
            dpi = double(dpi);
            if ~isscalar(dpi) || ~isreal(dpi) || ~isfinite(dpi) || ...
                    dpi <= 0 || dpi ~= fix(dpi)
                error("PlotVisualizer:InvalidDpi", ...
                    "dpi must be a positive integer.");
            end

            obj.Dpi = dpi;
        end

        function filePath = plotLossSurface(obj, lossFunction, outputPath, ...
                xLimits, yLimits, zLimits, resolution)
            %PLOTLOSSURFACE Render the three-dimensional loss surface.
            %
            %   PATH = PLOTLOSSURFACE(OBJ, LOSSFUNCTION, OUTPUTPATH, ...
            %   XLIMITS, YLIMITS, ZLIMITS) writes a PNG to OUTPUTPATH. When
            %   ZLIMITS is non-empty it clips both the vertical axis and the
            %   color scale, which keeps the Rosenbrock surface readable.

            if nargin < 7 || isempty(resolution)
                resolution = 150;
            end

            lossFunction = obj.validateLossFunction(lossFunction);
            xLimits = obj.validateLimits(xLimits, 'xLimits');
            yLimits = obj.validateLimits(yLimits, 'yLimits');
            if isempty(zLimits)
                zLimits = [];
            else
                zLimits = obj.validateLimits(zLimits, 'zLimits');
            end
            resolution = obj.validateResolution(resolution);

            [gridX, gridY, gridZ] = obj.buildGrid( ...
                lossFunction, xLimits, yLimits, resolution);
            filePath = obj.prepareOutputPath(outputPath);

            figureHandle = figure('Visible', 'off', 'Color', 'w');
            cleanup = onCleanup(@() close(figureHandle)); %#ok<NASGU>
            set(figureHandle, 'Position', [100, 100, 1000, 750]);

            axesHandle = axes('Parent', figureHandle);
            surf(axesHandle, gridX, gridY, gridZ, 'EdgeColor', 'none');
            shading(axesHandle, 'interp');
            colormap(axesHandle, parula(256));

            hold(axesHandle, 'on');
            minimumHandle = [];
            if ~isempty(lossFunction.KnownMinimizer)
                minimizer = lossFunction.KnownMinimizer;
                minimumValue = lossFunction.evaluate(minimizer);
                plot3(axesHandle, minimizer(1), minimizer(2), minimumValue, ...
                    'x', 'Color', 'k', 'MarkerSize', 14, 'LineWidth', 3.0);
                minimumHandle = plot3(axesHandle, ...
                    minimizer(1), minimizer(2), minimumValue, ...
                    'x', 'Color', [1.0, 0.8196, 0.4], ...
                    'MarkerSize', 12, 'LineWidth', 2.2);
            end
            hold(axesHandle, 'off');

            if ~isempty(minimumHandle) && isgraphics(minimumHandle)
                legend(axesHandle, minimumHandle, 'Bilinen Minimum', ...
                    'Location', 'northeast');
            end

            xlim(axesHandle, xLimits);
            ylim(axesHandle, yLimits);
            if ~isempty(zLimits)
                zlim(axesHandle, zLimits);
                set(axesHandle, 'CLim', zLimits);
            end

            xlabel(axesHandle, 'x');
            ylabel(axesHandle, 'y');
            zlabel(axesHandle, 'Kayıp Değeri');
            titleHandle = title(axesHandle, ...
                interface_adapters.Labels.lossLabel(lossFunction.Name) ...
                + " — 3B Kayıp Yüzeyi");
            titleHandle.FontSize = 15;
            view(axesHandle, -60, 35);

            colorbarHandle = colorbar(axesHandle);
            colorbarHandle.Label.String = 'Kayıp Değeri';
            if ~isempty(zLimits)
                colorbarHandle.Ticks = linspace(zLimits(1), zLimits(2), 6);
            end

            obj.saveFigure(figureHandle, filePath);
        end

        function filePath = plotTrajectories(obj, benchmark, outputPath, ...
                xLimits, yLimits, resolution)
            %PLOTTRAJECTORIES Render the contour map and optimizer paths.
            %
            %   PATH = PLOTTRAJECTORIES(OBJ, BENCHMARK, OUTPUTPATH, ...
            %   XLIMITS, YLIMITS) writes a PNG with log-spaced filled contours
            %   and one colored polyline per optimizer.

            if nargin < 6 || isempty(resolution)
                resolution = 180;
            end

            if ~isa(benchmark, 'use_cases.BenchmarkResult')
                error("PlotVisualizer:InvalidBenchmark", ...
                    "benchmark must be a use_cases.BenchmarkResult instance.");
            end

            lossFunction = obj.validateLossFunction(benchmark.LossFunction);
            xLimits = obj.validateLimits(xLimits, 'xLimits');
            yLimits = obj.validateLimits(yLimits, 'yLimits');
            resolution = obj.validateResolution(resolution);

            [gridX, gridY, gridZ] = obj.buildGrid( ...
                lossFunction, xLimits, yLimits, resolution);
            levels = obj.contourLevels(gridZ);
            ticks = obj.colorbarTicks(levels);
            filePath = obj.prepareOutputPath(outputPath);

            figureHandle = figure('Visible', 'off', 'Color', 'w');
            cleanup = onCleanup(@() close(figureHandle)); %#ok<NASGU>
            set(figureHandle, 'Position', [100, 100, 1000, 800]);

            axesHandle = axes('Parent', figureHandle);
            contourf(axesHandle, gridX, gridY, gridZ, levels, ...
                'LineColor', 'none');
            hold(axesHandle, 'on');
            contour(axesHandle, gridX, gridY, gridZ, levels, ...
                'LineColor', [0.86, 0.86, 0.86], 'LineWidth', 0.25);

            handles = cell(0, 1);
            labels = cell(0, 1);
            for index = 1:numel(benchmark.Results)
                result = benchmark.Results{index};
                points = obj.subsample(result.Trajectory, 1200);
                color = obj.algorithmColor(result.Algorithm, index);

                lineHandle = plot(axesHandle, points(1, :), points(2, :), ...
                    'Color', color, 'LineWidth', 2.2);
                handles{end + 1, 1} = lineHandle;
                labels{end + 1, 1} = sprintf( ...
                    '%s (%d adım, hata=%.2e)', ...
                    char(interface_adapters.Labels.algorithmLabel( ...
                        result.Algorithm)), ...
                    result.Iterations, result.FinalLoss);

                plot(axesHandle, points(1, end), points(2, end), 'o', ...
                    'Color', color, 'MarkerFaceColor', color, ...
                    'MarkerEdgeColor', 'w', 'MarkerSize', 7);
            end

            start = benchmark.InitialParameters;
            lineHandle = plot(axesHandle, start(1), start(2), '*', ...
                'Color', 'k', 'MarkerSize', 13, 'LineWidth', 1.3);
            handles{end + 1, 1} = lineHandle;
            labels{end + 1, 1} = 'Başlangıç Noktası';

            if ~isempty(lossFunction.KnownMinimizer)
                minimizer = lossFunction.KnownMinimizer;
                plot(axesHandle, minimizer(1), minimizer(2), 'x', ...
                    'Color', 'k', 'MarkerSize', 15, 'LineWidth', 3.4);
                lineHandle = plot(axesHandle, minimizer(1), minimizer(2), 'x', ...
                    'Color', [1.0, 0.8196, 0.4], ...
                    'MarkerSize', 12.5, 'LineWidth', 2.4);
                handles{end + 1, 1} = lineHandle;
                labels{end + 1, 1} = 'Bilinen Minimum';
            end
            hold(axesHandle, 'off');

            axis(axesHandle, 'equal');
            xlim(axesHandle, xLimits);
            ylim(axesHandle, yLimits);

            xlabel(axesHandle, 'x');
            ylabel(axesHandle, 'y');
            titleHandle = title(axesHandle, ...
                interface_adapters.Labels.lossLabel(lossFunction.Name) ...
                + " — Algoritma Yörüngeleri");
            titleHandle.FontSize = 15;
            grid(axesHandle, 'on');
            set(axesHandle, 'GridColor', [1, 1, 1], 'GridAlpha', 0.18);

            colorbarHandle = colorbar(axesHandle);
            colorbarHandle.Label.String = 'Kayıp Değeri';
            colorbarHandle.Ticks = ticks;

            legend(axesHandle, [handles{:}], labels, ...
                'Location', 'best', 'FontSize', 9);

            obj.saveFigure(figureHandle, filePath);
        end

        function filePath = plotConvergenceCurves(obj, benchmark, outputPath)
            %PLOTCONVERGENCECURVES Render loss histories on a log y-axis.
            %
            %   PATH = PLOTCONVERGENCECURVES(OBJ, BENCHMARK, OUTPUTPATH)
            %   writes one semi-logarithmic curve per optimizer. Zero losses
            %   (for example the one-step Newton quadratic solution) are
            %   lifted to 1e-30 so that every curve remains visible; tiny
            %   positive losses below that visual floor are preserved.

            if ~isa(benchmark, 'use_cases.BenchmarkResult')
                error("PlotVisualizer:InvalidBenchmark", ...
                    "benchmark must be a use_cases.BenchmarkResult instance.");
            end

            filePath = obj.prepareOutputPath(outputPath);

            figureHandle = figure('Visible', 'off', 'Color', 'w');
            cleanup = onCleanup(@() close(figureHandle)); %#ok<NASGU>
            set(figureHandle, 'Position', [100, 100, 1000, 700]);

            axesHandle = axes('Parent', figureHandle);
            hold(axesHandle, 'on');

            handles = cell(0, 1);
            labels = cell(0, 1);
            for index = 1:numel(benchmark.Results)
                result = benchmark.Results{index};
                history = result.LossHistory(:);
                iterations = (0:(numel(history) - 1)).';
                plottedLoss = max(history, 1e-30);
                color = obj.algorithmColor(result.Algorithm, index);

                lineHandle = plot(axesHandle, iterations, plottedLoss, ...
                    'Color', color, 'LineWidth', 2.2);
                handles{end + 1, 1} = lineHandle;
                labels{end + 1, 1} = sprintf( ...
                    '%s (%d adım, son hata=%.2e)', ...
                    char(interface_adapters.Labels.algorithmLabel( ...
                        result.Algorithm)), ...
                    result.Iterations, result.FinalLoss);
            end
            hold(axesHandle, 'off');

            set(axesHandle, 'YScale', 'log');
            xlabel(axesHandle, 'İterasyon');
            ylabel(axesHandle, 'Kayıp Değeri');
            titleHandle = title(axesHandle, ...
                interface_adapters.Labels.lossLabel( ...
                    benchmark.LossFunction.Name) ...
                + " - Yakınsama Eğrileri");
            titleHandle.FontSize = 15;
            grid(axesHandle, 'on');
            set(axesHandle, 'GridAlpha', 0.35, ...
                'XGrid', 'on', 'YGrid', 'on', 'YMinorGrid', 'on');

            legend(axesHandle, [handles{:}], labels, ...
                'Location', 'best', 'FontSize', 9);

            obj.saveFigure(figureHandle, filePath);
        end
    end

    methods (Access = private)
        function lossFunction = validateLossFunction(~, lossFunction)
            %VALIDATELOSSFUNCTION Ensure a two-dimensional loss is supplied.

            if ~isa(lossFunction, 'domain.LossFunction')
                error("PlotVisualizer:InvalidLossFunction", ...
                    "lossFunction must be an implementation of domain.LossFunction.");
            end
            if lossFunction.Dimension ~= 2
                error("PlotVisualizer:UnsupportedDimension", ...
                    "Visualization is only available for two-dimensional losses.");
            end
        end

        function limits = validateLimits(~, limits, name)
            %VALIDATELIMITS Convert LIMITS to an increasing 1-by-2 row vector.

            if ~isnumeric(limits) && ~islogical(limits)
                error("PlotVisualizer:InvalidLimits", ...
                    "%s must be a numeric two-element vector.", name);
            end

            limits = double(limits(:));
            if numel(limits) ~= 2 || ~isreal(limits) || ...
                    any(~isfinite(limits))
                error("PlotVisualizer:InvalidLimits", ...
                    "%s must contain two finite real values.", name);
            end
            if limits(1) >= limits(2)
                error("PlotVisualizer:InvalidLimits", ...
                    "%s must be strictly increasing.", name);
            end

            limits = limits(:).';
        end

        function resolution = validateResolution(~, resolution)
            %VALIDATERESOLUTION Check the grid resolution.

            if ~isnumeric(resolution) && ~islogical(resolution)
                error("PlotVisualizer:InvalidResolution", ...
                    "resolution must be an integer of at least 10.");
            end

            resolution = double(resolution);
            if ~isscalar(resolution) || ~isreal(resolution) || ...
                    ~isfinite(resolution) || resolution < 10 || ...
                    resolution ~= fix(resolution)
                error("PlotVisualizer:InvalidResolution", ...
                    "resolution must be an integer of at least 10.");
            end
        end

        function filePath = prepareOutputPath(~, outputPath)
            %PREPAREOUTPUTPATH Convert the path and create its parent folder.

            filePath = char(string(outputPath));
            folder = fileparts(filePath);
            if ~isempty(folder) && exist(folder, 'dir') ~= 7
                mkdir(folder);
            end
        end

        function [gridX, gridY, gridZ] = buildGrid(~, lossFunction, ...
                xLimits, yLimits, resolution)
            %BUILDGRID Sample the loss on a uniform resolution-by-resolution grid.

            xValues = linspace(xLimits(1), xLimits(2), resolution);
            yValues = linspace(yLimits(1), yLimits(2), resolution);
            [gridX, gridY] = meshgrid(xValues, yValues);
            gridZ = zeros(resolution, resolution);

            for row = 1:resolution
                for column = 1:resolution
                    gridZ(row, column) = lossFunction.evaluate( ...
                        [xValues(column); yValues(row)]);
                end
            end
        end

        function levels = contourLevels(~, gridZ)
            %CONTOURLEVELS Build log-spaced levels between 1e-9 and the peak.

            positive = gridZ(gridZ > 0.0);
            if isempty(positive)
                lowest = 1e-9;
            else
                lowest = min(positive);
            end
            lowest = max(lowest, 1e-9);
            highest = max(max(gridZ(:)), lowest * 10.0);

            levels = logspace(log10(lowest), log10(highest), 55);
        end

        function ticks = colorbarTicks(~, levels)
            %COLORBARTICKS Return readable power-of-ten colorbar ticks.

            lowestExponent = ceil(log10(levels(1)));
            highestExponent = floor(log10(levels(end)));
            if lowestExponent > highestExponent
                ticks = linspace(levels(1), levels(end), 5);
                return;
            end

            exponentCount = highestExponent - lowestExponent + 1;
            step = max(1, ceil(exponentCount / 7));
            ticks = 10.0 .^ (lowestExponent:step:highestExponent);
        end

        function points = subsample(~, points, maxPoints)
            %SUBSAMPLE Keep at most MAXPOINTS evenly spaced trajectory points.

            count = size(points, 2);
            if count <= maxPoints
                return;
            end

            indices = unique(round(linspace(1, count, maxPoints)));
            points = points(:, indices);
        end

        function color = algorithmColor(~, name, index)
            %ALGORITHMCOLOR Map an optimizer name to its fixed RGB color.

            switch char(string(name))
                case 'Gradient Descent'
                    color = [0.8392, 0.1529, 0.1569];
                case 'Adam'
                    color = [0.1216, 0.4667, 0.7059];
                case 'Newton-Raphson'
                    color = [0.1725, 0.6275, 0.1725];
                otherwise
                    fallback = [ ...
                        0.5804, 0.4039, 0.7412;
                        1.0000, 0.4980, 0.0549;
                        0.5490, 0.3373, 0.2941;
                        0.8902, 0.4667, 0.7608];
                    color = fallback( ...
                        mod(index - 1, size(fallback, 1)) + 1, :);
            end
        end

        function saveFigure(obj, figureHandle, filePath)
            %SAVEFIGURE Write the figure to PATH as a PNG file.

            set(figureHandle, 'PaperPositionMode', 'auto');
            print(figureHandle, filePath, '-dpng', sprintf('-r%d', obj.Dpi));
        end
    end
end
