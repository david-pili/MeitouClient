using Meitou.Game.Rendering.Frame;
using Meitou.Game.Rendering.Gpu.Core;
using Silk.NET.Vulkan;

namespace Meitou.Game.Rendering.Gpu;

/// <summary>
/// Four-part <c>VK_EXT_graphics_pipeline_library</c> cache (<see cref="PipelineLibrary"/>): splits graphics pipelines into reusable Vertex Input,
/// Pre-Rasterization Shaders, Fragment Shader, and Fragment Output Interface sub-libraries and links them via
/// <see cref="PipelineLibraryCreateInfoKHR"/>. Sub-libraries holding shader modules or layouts are keyed by monotonic
/// <see cref="VulkanProgram.Id"/> and pruned in <see cref="Forget"/> so recycled Vulkan handles never alias.
/// </summary>
internal sealed unsafe class GplPipelineCache : IDisposable
{
    #region Keys and state

    /// <summary>
    /// Key for the vertex input interface sub-library (<see cref="GraphicsPipelineLibraryFlagsEXT.VertexInputInterfaceBitExt"/>).
    /// </summary>
    readonly record struct VertexInputKey(VertexLayout Vertex, PrimitiveType Topology);

    /// <summary>
    /// Key for the pre-rasterization shader sub-library (<see cref="GraphicsPipelineLibraryFlagsEXT.PreRasterizationShadersBitExt"/>).
    /// </summary>
    readonly record struct PreRasterKey(ulong ProgramId, bool DepthClamp, PolygonKind Polygon, bool ShadingRate, bool FullRate);

    /// <summary>
    /// Key for the fragment shader sub-library (<see cref="GraphicsPipelineLibraryFlagsEXT.FragmentShaderBitExt"/>).
    /// </summary>
    readonly record struct FragmentShaderKey(ulong ProgramId, int Samples, bool AlphaToCoverage, bool ShadingRate, bool FullRate);

    /// <summary>
    /// Key for the fragment output interface sub-library (<see cref="GraphicsPipelineLibraryFlagsEXT.FragmentOutputInterfaceBitExt"/>).
    /// </summary>
    readonly record struct FragmentOutputKey(AttachmentFormats Targets, BlendState Blend, ColorMask ColourMask, ColorMask ExtraMask,
        ColorMask Extra2Mask, ColorMask Extra3Mask, bool AlphaToCoverage);

    /// <summary>
    /// Dynamic states belonging to pre-rasterization shader state.
    /// </summary>
    static readonly DynamicState[] PreRasterDynamic =
    [
        DynamicState.Viewport, DynamicState.Scissor, DynamicState.DepthBias, DynamicState.CullMode, DynamicState.FrontFace,
        DynamicState.DepthBiasEnable,
    ];

    /// <summary>
    /// Dynamic states belonging to fragment shader state.
    /// </summary>
    static readonly DynamicState[] FragmentDynamic =
    [
        DynamicState.DepthTestEnable, DynamicState.DepthWriteEnable, DynamicState.DepthCompareOp,
    ];

    /// <summary>
    /// Device owning the cached pipeline libraries.
    /// </summary>
    readonly VulkanDevice _device;

    /// <summary>
    /// Guards the four sub-library tables and <see cref="_forgotten"/>.
    /// </summary>
    readonly object _gate = new();

    /// <summary>
    /// Cached vertex-input sub-libraries.
    /// </summary>
    readonly Dictionary<VertexInputKey, Pipeline> _vertexInput = [];

    /// <summary>
    /// Cached pre-rasterization sub-libraries.
    /// </summary>
    readonly Dictionary<PreRasterKey, Pipeline> _preRaster = [];

    /// <summary>
    /// Cached fragment-shader sub-libraries.
    /// </summary>
    readonly Dictionary<FragmentShaderKey, Pipeline> _fragmentShader = [];

    /// <summary>
    /// Cached fragment-output sub-libraries.
    /// </summary>
    readonly Dictionary<FragmentOutputKey, Pipeline> _fragmentOutput = [];

    /// <summary>
    /// Monotonic <see cref="VulkanProgram.Id"/> values already forgotten so an in-flight worker never caches a stale entry.
    /// </summary>
    readonly HashSet<ulong> _forgotten = [];

    #endregion

    #region Construction and linking

    /// <summary>
    /// Creates a GPL sub-library cache on <paramref name="device"/>.
    /// </summary>
    public GplPipelineCache(VulkanDevice device) => _device = device;

    /// <summary>
    /// Links a graphics pipeline for <paramref name="desc"/> and <paramref name="program"/> from the four cached sub-libraries.
    /// </summary>
    public Pipeline CreateGraphics(in GraphicsPipelineDesc desc, VulkanProgram program, ColorMask extraMask, ColorMask extra2Mask,
        ColorMask extra3Mask)
    {
        var vtxKey = new VertexInputKey(desc.Vertex, desc.Topology);
        var preKey = new PreRasterKey(program.Id, desc.DepthClamp, desc.Polygon, desc.Targets.ShadingRate, program.FragmentDiscards);
        var fsKey = new FragmentShaderKey(program.Id, desc.Targets.Samples, desc.AlphaToCoverage, desc.Targets.ShadingRate,
            program.FragmentDiscards);
        var outKey = new FragmentOutputKey(desc.Targets with { ShadingRate = false }, desc.Blend, desc.ColourMask, extraMask, extra2Mask,
            extra3Mask, desc.AlphaToCoverage);

        Pipeline vtxLib = GetOrCreateVertexInput(vtxKey);
        Pipeline preLib = GetOrCreatePreRaster(preKey, program);
        Pipeline fsLib = GetOrCreateFragmentShader(fsKey, desc.Targets, program);
        Pipeline outLib = GetOrCreateFragmentOutput(outKey);

        var libs = stackalloc Pipeline[4] { vtxLib, preLib, fsLib, outLib };
        var libInfo = new PipelineLibraryCreateInfoKHR
        {
            SType = StructureType.PipelineLibraryCreateInfoKhr,
            LibraryCount = 4,
            PLibraries = libs,
        };
        var info = new GraphicsPipelineCreateInfo
        {
            SType = StructureType.GraphicsPipelineCreateInfo,
            PNext = &libInfo,
            Flags = desc.Targets.ShadingRate ? PipelineCreateFlags.CreateRenderingFragmentShadingRateAttachmentBitKhr : 0,
            Layout = program.Layout,
        };
        var result = _device.Vk.CreateGraphicsPipelines(_device.Device, _device.PipelineCache, 1, &info, null, out var pipeline);
        VulkanException.Check(result, "vkCreateGraphicsPipelines (GPL link)");
        Shaders.ShaderWork.CountPipeline();
        return pipeline;
    }

    #endregion

    #region Sub-library creation

    /// <summary>
    /// Returns a cached vertex-input sub-library or creates one outside <see cref="_gate"/>.
    /// </summary>
    Pipeline GetOrCreateVertexInput(in VertexInputKey key)
    {
        lock (_gate)
            if (_vertexInput.TryGetValue(key, out var hit)) return hit;

        Pipeline created = CreateVertexInput(key.Vertex.Inputs, key.Topology);
        lock (_gate)
        {
            if (_vertexInput.TryGetValue(key, out var raced))
            {
                _device.Vk.DestroyPipeline(_device.Device, created, null);
                return raced;
            }

            _vertexInput[key] = created;
            return created;
        }
    }

    /// <summary>
    /// Returns a cached pre-rasterization sub-library or creates one outside <see cref="_gate"/>.
    /// </summary>
    Pipeline GetOrCreatePreRaster(in PreRasterKey key, VulkanProgram program)
    {
        lock (_gate)
            if (_preRaster.TryGetValue(key, out var hit)) return hit;

        Pipeline created = CreatePreRaster(key, program);
        lock (_gate)
        {
            if (_forgotten.Contains(key.ProgramId))
            {
                _device.Vk.DestroyPipeline(_device.Device, created, null);
                throw new ObjectDisposedException(program.Name);
            }

            if (_preRaster.TryGetValue(key, out var raced))
            {
                _device.Vk.DestroyPipeline(_device.Device, created, null);
                return raced;
            }

            _preRaster[key] = created;
            return created;
        }
    }

    /// <summary>
    /// Returns a cached fragment-shader sub-library or creates one outside <see cref="_gate"/>.
    /// </summary>
    Pipeline GetOrCreateFragmentShader(in FragmentShaderKey key, AttachmentFormats targets, VulkanProgram program)
    {
        lock (_gate)
            if (_fragmentShader.TryGetValue(key, out var hit)) return hit;

        Pipeline created = CreateFragmentShader(key, targets, program);
        lock (_gate)
        {
            if (_forgotten.Contains(key.ProgramId))
            {
                _device.Vk.DestroyPipeline(_device.Device, created, null);
                throw new ObjectDisposedException(program.Name);
            }

            if (_fragmentShader.TryGetValue(key, out var raced))
            {
                _device.Vk.DestroyPipeline(_device.Device, created, null);
                return raced;
            }

            _fragmentShader[key] = created;
            return created;
        }
    }

    /// <summary>
    /// Returns a cached fragment-output sub-library or creates one outside <see cref="_gate"/>.
    /// </summary>
    Pipeline GetOrCreateFragmentOutput(in FragmentOutputKey key)
    {
        lock (_gate)
            if (_fragmentOutput.TryGetValue(key, out var hit)) return hit;

        Pipeline created = CreateFragmentOutput(key);
        lock (_gate)
        {
            if (_fragmentOutput.TryGetValue(key, out var raced))
            {
                _device.Vk.DestroyPipeline(_device.Device, created, null);
                return raced;
            }

            _fragmentOutput[key] = created;
            return created;
        }
    }

    /// <summary>
    /// Builds a <see cref="GraphicsPipelineLibraryFlagsEXT.VertexInputInterfaceBitExt"/> library.
    /// </summary>
    Pipeline CreateVertexInput(ReadOnlySpan<VertexInput> inputs, PrimitiveType topology)
    {
        int n = inputs.Length;
        var vbind = stackalloc VertexInputBindingDescription[Math.Max(n, 1)];
        var vattr = stackalloc VertexInputAttributeDescription[Math.Max(n, 1)];
        PipelineFactory.FillVertexInputs(inputs, vbind, vattr);
        var vertexInput = PipelineFactory.VertexInputState(n, vbind, vattr);
        var assembly = new PipelineInputAssemblyStateCreateInfo
        {
            SType = StructureType.PipelineInputAssemblyStateCreateInfo,
            Topology = GlConventions.Topology(topology),
        };
        var gpl = new GraphicsPipelineLibraryCreateInfoEXT
        {
            SType = StructureType.GraphicsPipelineLibraryCreateInfoExt,
            Flags = GraphicsPipelineLibraryFlagsEXT.VertexInputInterfaceBitExt,
        };
        var info = new GraphicsPipelineCreateInfo
        {
            SType = StructureType.GraphicsPipelineCreateInfo,
            PNext = &gpl,
            Flags = PipelineCreateFlags.CreateLibraryBitKhr,
            PVertexInputState = &vertexInput,
            PInputAssemblyState = &assembly,
        };
        var result = _device.Vk.CreateGraphicsPipelines(_device.Device, _device.PipelineCache, 1, &info, null, out var pipeline);
        VulkanException.Check(result, "vkCreateGraphicsPipelines (GPL vertex input)");
        return pipeline;
    }

    /// <summary>
    /// Builds a <see cref="GraphicsPipelineLibraryFlagsEXT.PreRasterizationShadersBitExt"/> library.
    /// </summary>
    Pipeline CreatePreRaster(in PreRasterKey key, VulkanProgram program)
    {
        var entry = "main"u8;
        var viewportState = new PipelineViewportStateCreateInfo
        {
            SType = StructureType.PipelineViewportStateCreateInfo,
            ViewportCount = 1,
            ScissorCount = 1,
        };
        var raster = PipelineFactory.RasterizationState(_device, key.DepthClamp, key.Polygon);
        var rate = PipelineFactory.ShadingRateState(key.FullRate);
        var gpl = new GraphicsPipelineLibraryCreateInfoEXT
        {
            SType = StructureType.GraphicsPipelineLibraryCreateInfoExt,
            PNext = key.ShadingRate ? &rate : null,
            Flags = GraphicsPipelineLibraryFlagsEXT.PreRasterizationShadersBitExt,
        };
        fixed (DynamicState* dynamics = PreRasterDynamic)
        fixed (byte* name = entry)
        {
            var dynamic = new PipelineDynamicStateCreateInfo
            {
                SType = StructureType.PipelineDynamicStateCreateInfo,
                DynamicStateCount = (uint)PreRasterDynamic.Length,
                PDynamicStates = dynamics,
            };
            var stages = stackalloc PipelineShaderStageCreateInfo[3];
            uint stageCount = 1;
            stages[0] = new PipelineShaderStageCreateInfo
            {
                SType = StructureType.PipelineShaderStageCreateInfo,
                Stage = ShaderStageFlags.VertexBit,
                Module = program.VertexModule,
                PName = name,
            };
            bool tessellated = program.Tessellated;
            if (tessellated)
            {
                stages[1] = new PipelineShaderStageCreateInfo
                {
                    SType = StructureType.PipelineShaderStageCreateInfo,
                    Stage = ShaderStageFlags.TessellationControlBit,
                    Module = program.TessControlModule,
                    PName = name,
                };
                stages[2] = new PipelineShaderStageCreateInfo
                {
                    SType = StructureType.PipelineShaderStageCreateInfo,
                    Stage = ShaderStageFlags.TessellationEvaluationBit,
                    Module = program.TessEvaluationModule,
                    PName = name,
                };
                stageCount = 3;
            }

            var origin = new PipelineTessellationDomainOriginStateCreateInfo
            {
                SType = StructureType.PipelineTessellationDomainOriginStateCreateInfo,
                DomainOrigin = TessellationDomainOrigin.LowerLeft,
            };
            var tessellation = new PipelineTessellationStateCreateInfo
            {
                SType = StructureType.PipelineTessellationStateCreateInfo,
                PNext = &origin,
                PatchControlPoints = 3,
            };
            var flags = PipelineCreateFlags.CreateLibraryBitKhr
                | (key.ShadingRate ? PipelineCreateFlags.CreateRenderingFragmentShadingRateAttachmentBitKhr : 0);
            var info = new GraphicsPipelineCreateInfo
            {
                SType = StructureType.GraphicsPipelineCreateInfo,
                PNext = &gpl,
                Flags = flags,
                StageCount = stageCount,
                PStages = stages,
                PTessellationState = tessellated ? &tessellation : null,
                PViewportState = &viewportState,
                PRasterizationState = &raster,
                PDynamicState = &dynamic,
                Layout = program.Layout,
            };
            var result = _device.Vk.CreateGraphicsPipelines(_device.Device, _device.PipelineCache, 1, &info, null, out var pipeline);
            VulkanException.Check(result, "vkCreateGraphicsPipelines (GPL pre-raster)");
            return pipeline;
        }
    }

    /// <summary>
    /// Builds a <see cref="GraphicsPipelineLibraryFlagsEXT.FragmentShaderBitExt"/> library.
    /// </summary>
    Pipeline CreateFragmentShader(in FragmentShaderKey key, AttachmentFormats targets, VulkanProgram program)
    {
        var entry = "main"u8;
        var multisample = PipelineFactory.MultisampleState(targets, key.AlphaToCoverage);
        var depthStencil = new PipelineDepthStencilStateCreateInfo { SType = StructureType.PipelineDepthStencilStateCreateInfo };
        var rate = PipelineFactory.ShadingRateState(key.FullRate);
        var gpl = new GraphicsPipelineLibraryCreateInfoEXT
        {
            SType = StructureType.GraphicsPipelineLibraryCreateInfoExt,
            PNext = key.ShadingRate ? &rate : null,
            Flags = GraphicsPipelineLibraryFlagsEXT.FragmentShaderBitExt,
        };
        fixed (DynamicState* dynamics = FragmentDynamic)
        fixed (byte* name = entry)
        {
            var dynamic = new PipelineDynamicStateCreateInfo
            {
                SType = StructureType.PipelineDynamicStateCreateInfo,
                DynamicStateCount = (uint)FragmentDynamic.Length,
                PDynamicStates = dynamics,
            };
            var stage = new PipelineShaderStageCreateInfo
            {
                SType = StructureType.PipelineShaderStageCreateInfo,
                Stage = ShaderStageFlags.FragmentBit,
                Module = program.FragmentModule,
                PName = name,
            };
            var flags = PipelineCreateFlags.CreateLibraryBitKhr
                | (key.ShadingRate ? PipelineCreateFlags.CreateRenderingFragmentShadingRateAttachmentBitKhr : 0);
            var info = new GraphicsPipelineCreateInfo
            {
                SType = StructureType.GraphicsPipelineCreateInfo,
                PNext = &gpl,
                Flags = flags,
                StageCount = 1,
                PStages = &stage,
                PMultisampleState = &multisample,
                PDepthStencilState = &depthStencil,
                PDynamicState = &dynamic,
                Layout = program.Layout,
            };
            var result = _device.Vk.CreateGraphicsPipelines(_device.Device, _device.PipelineCache, 1, &info, null, out var pipeline);
            VulkanException.Check(result, "vkCreateGraphicsPipelines (GPL fragment shader)");
            return pipeline;
        }
    }

    /// <summary>
    /// Builds a <see cref="GraphicsPipelineLibraryFlagsEXT.FragmentOutputInterfaceBitExt"/> library.
    /// </summary>
    Pipeline CreateFragmentOutput(in FragmentOutputKey key)
    {
        var multisample = PipelineFactory.MultisampleState(key.Targets, key.AlphaToCoverage);
        var attachments = stackalloc PipelineColorBlendAttachmentState[4];
        uint colourCount = PipelineFactory.FillBlendAttachments(_device, key.Blend, key.ColourMask,
            (key.ExtraMask, key.Extra2Mask, key.Extra3Mask), key.Targets, attachments);
        var blend = PipelineFactory.ColourBlendState(colourCount, attachments);
        var colourFormats = stackalloc Format[4]
        {
            GlConventions.VkFormatOrUndefined(key.Targets.Colour),
            GlConventions.VkFormatOrUndefined(key.Targets.Extra),
            GlConventions.VkFormatOrUndefined(key.Targets.Extra2),
            GlConventions.VkFormatOrUndefined(key.Targets.Extra3),
        };
        var rendering = PipelineFactory.RenderingInfo(key.Targets, colourCount, colourFormats);
        var gpl = new GraphicsPipelineLibraryCreateInfoEXT
        {
            SType = StructureType.GraphicsPipelineLibraryCreateInfoExt,
            PNext = &rendering,
            Flags = GraphicsPipelineLibraryFlagsEXT.FragmentOutputInterfaceBitExt,
        };
        var info = new GraphicsPipelineCreateInfo
        {
            SType = StructureType.GraphicsPipelineCreateInfo,
            PNext = &gpl,
            Flags = PipelineCreateFlags.CreateLibraryBitKhr,
            PMultisampleState = &multisample,
            PColorBlendState = &blend,
        };
        var result = _device.Vk.CreateGraphicsPipelines(_device.Device, _device.PipelineCache, 1, &info, null, out var pipeline);
        VulkanException.Check(result, "vkCreateGraphicsPipelines (GPL fragment output)");
        return pipeline;
    }

    #endregion

    #region Lifetime

    /// <summary>
    /// Removes all cached shader sub-libraries referencing <paramref name="programId"/> and appends their handles to <paramref name="doomed"/> for
    /// deferred destruction.
    /// </summary>
    public void Forget(ulong programId, List<Pipeline> doomed)
    {
        lock (_gate)
        {
            _forgotten.Add(programId);
            foreach (var k in _preRaster.Keys.Where(k => k.ProgramId == programId).ToList())
            {
                doomed.Add(_preRaster[k]);
                _preRaster.Remove(k);
            }

            foreach (var k in _fragmentShader.Keys.Where(k => k.ProgramId == programId).ToList())
            {
                doomed.Add(_fragmentShader[k]);
                _fragmentShader.Remove(k);
            }
        }
    }

    /// <summary>
    /// Destroys every cached sub-library immediately on teardown.
    /// </summary>
    public void Dispose()
    {
        lock (_gate)
        {
            foreach (var p in _vertexInput.Values) _device.Vk.DestroyPipeline(_device.Device, p, null);
            foreach (var p in _preRaster.Values) _device.Vk.DestroyPipeline(_device.Device, p, null);
            foreach (var p in _fragmentShader.Values) _device.Vk.DestroyPipeline(_device.Device, p, null);
            foreach (var p in _fragmentOutput.Values) _device.Vk.DestroyPipeline(_device.Device, p, null);
            _vertexInput.Clear();
            _preRaster.Clear();
            _fragmentShader.Clear();
            _fragmentOutput.Clear();
        }
    }

    #endregion
}
