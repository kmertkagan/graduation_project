classdef ConsoleReporter
    %CONSOLEREPORTER Print Turkish benchmark tables to a text stream.
    %
    %   The reporter is a pure presenter: it reads a use_cases.BenchmarkResult
    %   and never mutates it. Tables use the same column headers, alignment and
    %   numeric formatting as the Python reference implementation so that the
    %   two ports can be compared line by line.
    %
    %   Example
    %   -------
    %       reporter = interface_adapters.ConsoleReporter();
    %       reporter.printBenchmark(benchmark);
    %
    %       fileId = fopen('rapor.txt', 'w');
    %       reporter.printBenchmark(benchmark, fileId);
    %       fclose(fileId);
    %
    %   See also interface_adapters.Labels, use_cases.BenchmarkResult.

    methods
        function printBenchmark(obj, benchmark, fileId)
            %PRINTBENCHMARK Print one benchmark summary table.
            %
            %   PRINTBENCHMARK(OBJ, BENCHMARK) writes to standard output.
            %   PRINTBENCHMARK(OBJ, BENCHMARK, FILEID) writes to FILEID.

            if nargin < 3 || isempty(fileId)
                fileId = 1;
            end

            if ~isa(benchmark, 'use_cases.BenchmarkResult')
                error("ConsoleReporter:InvalidBenchmark", ...
                    "benchmark must be a use_cases.BenchmarkResult instance.");
            end

            headers = {'Algoritma', 'İterasyon', 'Süre (sn)', ...
                'Son Hata', 'En İyi Hata', 'Durum'};
            alignments = {'<', '>', '>', '>', '>', '<'};

            title = interface_adapters.Labels.lossLabel( ...
                benchmark.LossFunction.Name);
            startPoint = obj.formatStartPoint(benchmark.InitialParameters);

            results = benchmark.Results;
            rows = cell(1, numel(results));
            for index = 1:numel(results)
                result = results{index};
                rows{index} = { ...
                    char(interface_adapters.Labels.algorithmLabel( ...
                        result.Algorithm)), ...
                    sprintf('%d', result.Iterations), ...
                    sprintf('%.4f', result.ElapsedSeconds), ...
                    sprintf('%.3e', result.FinalLoss), ...
                    sprintf('%.3e', result.BestLoss), ...
                    char(interface_adapters.Labels.statusLabel( ...
                        result.Status))};
            end

            widths = zeros(1, numel(headers));
            for column = 1:numel(headers)
                width = numel(headers{column});
                for index = 1:numel(rows)
                    width = max(width, numel(rows{index}{column}));
                end
                widths(column) = width;
            end

            fprintf(fileId, '\n');
            fprintf(fileId, '=== %s ===\n', char(title));
            fprintf(fileId, 'Başlangıç noktası: (%s)\n', startPoint);
            fprintf(fileId, '%s\n', obj.formatRow( ...
                headers, widths, repmat({ '<' }, 1, numel(headers))));

            separators = cell(1, numel(widths));
            for column = 1:numel(widths)
                separators{column} = repmat('-', 1, widths(column));
            end
            fprintf(fileId, '%s\n', strjoin(separators, '-+-'));

            for index = 1:numel(rows)
                fprintf(fileId, '%s\n', obj.formatRow( ...
                    rows{index}, widths, alignments));
            end

            best = benchmark.BestResult;
            fprintf(fileId, ...
                'En düşük hataya ulaşan algoritma: %s (%.3e)\n', ...
                char(interface_adapters.Labels.algorithmLabel( ...
                    best.Algorithm)), ...
                best.BestLoss);
        end
    end

    methods (Access = private)
        function text = formatRow(~, cells, widths, alignments)
            %FORMATROW Pad and join the cells of one table row.

            parts = cell(1, numel(cells));
            for column = 1:numel(cells)
                padding = widths(column) - numel(cells{column});
                if padding < 0
                    padding = 0;
                end
                spaces = repmat(' ', 1, padding);
                if alignments{column} == '<'
                    parts{column} = [cells{column}, spaces];
                else
                    parts{column} = [spaces, cells{column}];
                end
            end
            text = strjoin(parts, ' | ');
        end

        function text = formatStartPoint(~, initialParameters)
            %FORMATSTARTPOINT Render the start vector as "x, y".

            values = initialParameters(:);
            parts = cell(1, numel(values));
            for index = 1:numel(values)
                parts{index} = sprintf('%.4f', values(index));
            end
            text = strjoin(parts, ', ');
        end
    end
end
