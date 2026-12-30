using System.Runtime.InteropServices;
using Meitou.Game.Rendering.Frame;
using Meitou.Game.Rendering.Gpu.Core;
using Meitou.Game.Rendering.Gpu.Shaders;
using Silk.NET.Vulkan;

namespace Meitou.Game.Rendering.Gpu;

/// <summary>
/// A subresource box touched by a render pass, compute storage write, or transfer that should revert to its read layout at pass/segment end.
/// </summary>
internal readonly record struct TouchedSubresource(int TextureIndex, int BaseLevel, int Levels, int BaseLayer, int Layers, bool IsDepth);

/// <summary>
/// The device doesn't have what the native renderer requires (owner decision 1).
/// </summary>
public sealed class GpuFeatureException(string message) : Exception(message);

/// <summary>
/// What the native API requires and what it may use (docs/renderer-native.md 1, owner decision 1).
/// </summary>
public sealed record GpuFeatures(bool Bindless, bool MultiDrawIndirect, bool DrawIndirectFirstInstance, bool DrawIndirectCount,
    bool ShaderDrawParameters, bool PushDescriptors, bool DebugLabels)
{
    /// <summary>
    /// What the device has enabled of the features the native API cares about.
    /// </summary>
    public static GpuFeatures Of(VulkanDevice d) => new(d.HasBindless, d.MultiDrawIndirect, d.DrawIndirectFirstInstance, d.DrawIndirectCount,
        d.ShaderDrawParameters, d.HasPushDescriptor, d.DebugUtils is not null);

    /// <summary>
    /// The required features the device lacks (empty when it has them all).
    /// </summary>
    public IReadOnlyList<string> Missing()
    {
        var m = new List<string>();
        if (!Bindless)
            m.Add("descriptor indexing (runtime descriptor arrays, partially bound, update after bind for sampled images, non-uniform indexing)");
        if (!MultiDrawIndirect) m.Add("multiDrawIndirect");
        if (!DrawIndirectFirstInstance) m.Add("drawIndirectFirstInstance");
        return m;
    }

    /// <summary>
    /// Throws <see cref="GpuFeatureException"/> naming what is missing.
    /// </summary>
    public void Require(string deviceName)
    {
        var missing = Missing();
        if (missing.Count > 0)
        {
            throw new GpuFeatureException($"The GPU '{deviceName}' lacks Vulkan features Meitou requires: {string.Join("; ", missing)}. " +
                "Update the graphics driver; GPUs from before NVIDIA Maxwell, AMD GCN or Intel Xe are not supported.");
        }
    }
}

/// <summary>
/// The native renderer API for one device (docs/renderer-native.md 2.2): what every renderer shares. The display (or a test) makes it from the device
/// and drives its frames (<see cref="BeginFrame"/>, <see cref="EndFrame"/>).
/// </summary>
public sealed unsafe partial class GpuContext : IDisposable, IGpuContext
{
    /// <summary>
    /// The context for a device: checks the required features (throws <see cref="GpuFeatureException"/> without them), then makes the shared services
    /// and the frame.
    /// </summary>
    public GpuContext(VulkanDevice device)
    {
        _standIns = new StandInTextures(this);   // made first, as its fields were initialised before the constructor ran
        Device = device;
        Features = GpuFeatures.Of(device);
        Features.Require(device.DeviceName);

        // The Vulkan backend relies on DepthConvention.Reversed keeping its default (true): its shaders get MEITOU_DEPTH_REVERSED.
        Defaults = new GpuDefaults(device);
        Samplers = new SamplerCache(device);
        Shaders = new ShaderLibrary(device);
        Pipelines = new PipelineLibrary(device, Shaders);
        var bindless = new BindlessTable(device);
        Bindless = bindless;
        Shaders.BindlessLayout = bindless.Layout;
        SetFreedStandIns(bindless);
        Uploads = new Uploader(this);
        Frame = new GpuFrame(this);
    }

    /// <summary>
    /// What a freed index of the float colour arrays reads (<see cref="BindlessTable.SetStandIn"/>): their stand-ins, (0, 0, 0, 1).
    /// </summary>
    void SetFreedStandIns(BindlessTable bindless)
    {
        bindless.SetStandIn(BindlessKind.Texture2D, StandIn(SamplerDimension.Dim2D, arrayed: false));
        bindless.SetStandIn(BindlessKind.Texture2DArray, StandIn(SamplerDimension.Dim2D, arrayed: true));
        bindless.SetStandIn(BindlessKind.Cube, StandIn(SamplerDimension.Cube, arrayed: false));

        SampledTexture StandIn(SamplerDimension dimension, bool arrayed) =>
            _standIns.For(new SamplerInfo("", 0, 0, dimension, arrayed, false, false, ScalarKind.Float, 0));
    }

    /// <summary>
    /// The Vulkan device.
    /// </summary>
    public VulkanDevice Device { get; }

    /// <summary>
    /// What the device offers of the native API's features (checked at construction).
    /// </summary>
    public GpuFeatures Features { get; }

    /// <summary>
    /// Frame-global textures, blocks and uniform values by GLSL name (docs/renderer-native.md 4.3).
    /// </summary>
    public FrameGlobals Globals { get; } = new();

    /// <summary>
    /// What GL reads where nothing is bound: the dummy vertex buffer and the 1×1 stand-in textures (<see cref="GpuDefaults"/>).
    /// </summary>
    public GpuDefaults Defaults { get; }

    /// <summary>
    /// The sampler cache.
    /// </summary>
    public SamplerCache Samplers { get; }

    /// <summary>
    /// The shader library.
    /// </summary>
    public ShaderLibrary Shaders { get; }

    /// <summary>
    /// The pipeline cache.
    /// </summary>
    public PipelineLibrary Pipelines { get; }

    /// <inheritdoc/>
    public IGpuBindlessTable Bindless { get; }

    /// <summary>
    /// The uploads (staging copies into buffers and textures).
    /// </summary>
    public Uploader Uploads { get; }

    /// <summary>
    /// The frame being recorded.
    /// </summary>
    public GpuFrame Frame { get; }

    /// <summary>
    /// The frame as the seam's interface (<see cref="IGpuContext.Frame"/>).
    /// </summary>
    IGpuFrame IGpuContext.Frame => Frame;

    /// <summary>
    /// The services as the seam's interfaces (<see cref="IGpuContext"/>; the renderers on the concrete context keep the backend's classes).
    /// </summary>
    IGpuShaders IGpuContext.Shaders => Shaders;

    /// <inheritdoc/>
    IGpuPipelines IGpuContext.Pipelines => Pipelines;

    /// <inheritdoc/>
    IGpuSamplers IGpuContext.Samplers => Samplers;

    /// <inheritdoc/>
    IGpuUploads IGpuContext.Uploads => Uploads;

    /// <summary>
    /// The upscaler's texture LOD bias: added to the mip level of every mipmapped fetch (set by the post-processing chain).
    /// </summary>
    public float LodBias { get; set; }

    /// <summary>
    /// Whether the device is an integrated GPU (<see cref="VulkanDevice.IsIntegrated"/>: its budgets and star layers differ).
    /// </summary>
    public bool IsIntegrated => Device.IsIntegrated;

    /// <summary>
    /// Guards the pipelines of the program named <paramref name="program"/> against a driver fault (<see cref="PipelineLibrary.Guard"/>).
    /// </summary>
    public PipelineRecord GuardPipelines(string program) => Pipelines.Guard(program);

    /// <summary>
    /// The device limit a uniform buffer slice's offset must align to (the default blocks' slices).
    /// </summary>
    public ulong UniformBufferAlign => Device.Limits.MinUniformBufferOffsetAlignment;

    /// <inheritdoc/>
    public bool HasRayQuery => Device.HasRayQuery;

    /// <summary>
    /// Whether the device has tessellation shaders.
    /// </summary>
    public bool HasTessellation => Device.HasTessellation;

    /// <inheritdoc/>
    public bool HasFragmentStoresAndAtomics => Device.HasFragmentStoresAndAtomics;

    /// <inheritdoc/>
    public bool HasClipDistance => Device.HasClipDistance;

    /// <inheritdoc/>
    public int MaxSampleCount
    {
        get
        {
            var l = Device.Limits;
            uint both = (uint)(l.FramebufferColorSampleCounts & l.FramebufferDepthSampleCounts);
            int max = 1;
            while (max < 64 && (both & (uint)(max * 2)) != 0) max *= 2;
            return max;
        }
    }

    /// <inheritdoc/>
    public bool ConstantVertexAttributes => true;

    /// <summary>
    /// True: Vulkan's render targets have row 0 at the bottom.
    /// </summary>
    public bool RenderTargetsBottomUp => true;

    /// <inheritdoc/>
    public GpuBuffer DummyVertexArray(ScalarKind kind) => DummyVertex;

    /// <inheritdoc/>
    public int FramesInFlight => Device.Frames.Count;

    /// <summary>
    /// The most the sizes chosen from the budget are told on a small integrated heap (4 GB: the least size of each of them), however much system
    /// memory it shares: the chip is a slow one (an engine choice). The guard watches the whole of it (<see cref="VulkanDevice.VideoMemory"/>).
    /// </summary>
    const ulong SharedHeapSizing = 4UL << 30;

    /// <inheritdoc/>
    public ulong VideoMemoryBudget =>
        Device.Allocator.SharesSystemHeap ? Math.Min(Device.VideoMemory().Budget, SharedHeapSizing) : Device.VideoMemory().Budget;

    /// <inheritdoc/>
    public void DeferDelete(Action release) => Device.Frames.DeferDelete(release);

    /// <inheritdoc/>
    public IGpuReadback CreateReadback(ulong size, string name) => ReadbackBuffer.Create(this, size, name);

    /// <inheritdoc/>
    public bool FrameCompleted(long frame) => Device.Frames.CompletedFrame >= frame;

    /// <summary>
    /// Waits for the GPU, then copies level 0 / layer <paramref name="layer"/> of a colour texture into host memory (tests and tools; never inside a
    /// frame).
    /// </summary>
    public byte[] ReadBack(GpuTexture texture, int bytesPerTexel, int layer = 0)
    {
        Device.Frames.WaitAll();
        int w = texture.Desc.Width, h = texture.Desc.Height;
        ulong size = (ulong)(w * h * bytesPerTexel);
        var buffer = Device.Allocator.CreateBuffer(size, BufferUsageFlags.TransferDstBit, MemoryKind.Readback, "readback");
        try
        {
            var cb = Device.BeginImmediate();
            var srcLayout = Device.TransferSrcLayout;
            var barriers = new List<ImageMemoryBarrier2>(1);
            if (Device.OptimalLayouts)
            {
                Device.PlanTransition(texture.Index, 0, 1, layer, 1, srcLayout, PipelineStageFlags2.TransferBit, AccessFlags2.TransferReadBit,
                    barriers);
                FlushBarriers(Device.Vk, cb, barriers);
            }

            var region = new BufferImageCopy
            {
                ImageSubresource = new ImageSubresourceLayers(GlConventions.VkAspect(texture.Desc), 0, (uint)layer, 1),
                ImageExtent = new Extent3D((uint)w, (uint)h, 1),
            };
            Device.Vk.CmdCopyImageToBuffer(cb, Device.NativeImage(texture), srcLayout, buffer.Buffer, 1, &region);
            if (Device.OptimalLayouts && texture.Desc.Use.HasFlag(TextureUse.Sampled))
            {
                Device.PlanTransition(texture.Index, 0, 1, layer, 1, Device.ReadLayout(texture.Desc), PipelineStageFlags2.AllCommandsBit,
                    AccessFlags2.ShaderReadBit, barriers);
                FlushBarriers(Device.Vk, cb, barriers);
            }

            Device.EndImmediate(cb);
            Device.Allocator.Invalidate(buffer.Allocation);
            return new ReadOnlySpan<byte>(buffer.Mapped, (int)size).ToArray();
        }
        finally
        {
            Device.Allocator.Free(buffer);
        }
    }

    /// <summary>
    /// Waits for the device to go idle, then releases the frame, the frame loop, the pipelines, the bindless table, the shaders, the sets, the
    /// stand-ins, the samplers and the defaults.
    /// </summary>
    public void Dispose()
    {
        Device.WaitIdle();
        Frame.Dispose();
        DisposeFrameLoop();
        Pipelines.Dispose();
        Bindless.Dispose();
        Shaders.Dispose();
        DisposeSets();
        _standIns.Dispose();
        Samplers.Dispose();
        Defaults.Dispose();
    }

    #region Sets

    /// <summary>
    /// The descriptor pools the persistent sets come from, destroyed at teardown.
    /// </summary>
    readonly List<DescriptorPool> _persistentPools = [];

    /// <summary>
    /// A set that lives as long as the context, its slots written once from the bindings (the layout says what each slot holds and whether its offset
    /// comes at bind time — then the binding's offset is ignored and the bind's dynamic offset is used).
    /// </summary>
    public GpuSet CreateSet(GpuSetLayout layout, ReadOnlySpan<GpuBinding> bindings)
    {
        var set = AllocatePersistentSet(layout);
        var vkSet = Device.SetAt(set.Index);
        var writes = stackalloc WriteDescriptorSet[bindings.Length];
        var buffers = stackalloc DescriptorBufferInfo[bindings.Length];
        var images = stackalloc DescriptorImageInfo[bindings.Length];
        for (int i = 0; i < bindings.Length; i++)
        {
            var b = bindings[i];
            GpuSlot slot = default;
            bool found = false;
            var slots = layout.Slots;
            for (int s = 0; s < slots.Length; s++)
            {
                if (slots[s].Binding != b.Slot) continue;

                slot = slots[s];
                found = true;
                break;
            }
            if (!found) throw new InvalidOperationException($"No descriptor slot at binding {b.Slot}.");
            writes[i] = new WriteDescriptorSet { SType = StructureType.WriteDescriptorSet, DstSet = vkSet, DstBinding = b.Slot, DescriptorCount = 1 };
            var at = slot.OffsetAtBind ? 0UL : b.Buffer.Offset;
            switch (slot.Kind)
            {
                case GpuSlotKind.UniformBuffer:
                    buffers[i] = new DescriptorBufferInfo(Device.BufferAt(b.Buffer.Buffer.Index), at, b.Buffer.Size);
                    writes[i].DescriptorType = slot.OffsetAtBind ? DescriptorType.UniformBufferDynamic : DescriptorType.UniformBuffer;
                    writes[i].PBufferInfo = &buffers[i];
                    break;
                case GpuSlotKind.StorageBuffer:
                    buffers[i] = new DescriptorBufferInfo(Device.BufferAt(b.Buffer.Buffer.Index), at, b.Buffer.Size);
                    writes[i].DescriptorType = slot.OffsetAtBind ? DescriptorType.StorageBufferDynamic : DescriptorType.StorageBuffer;
                    writes[i].PBufferInfo = &buffers[i];
                    break;
                case GpuSlotKind.CombinedSampler:
                    images[i] = new DescriptorImageInfo(Device.SamplerAt(b.Texture.Sampler.Index), Device.ViewAt(b.Texture.View.Index),
                        Device.ReadLayout(Device.IsDepthView(b.Texture.View.Index)));
                    writes[i].DescriptorType = DescriptorType.CombinedImageSampler;
                    writes[i].PImageInfo = &images[i];
                    break;
                case GpuSlotKind.StorageImage:
                    images[i] = new DescriptorImageInfo(default, Device.ViewAt(b.Texture.View.Index), ImageLayout.General);
                    writes[i].DescriptorType = DescriptorType.StorageImage;
                    writes[i].PImageInfo = &images[i];
                    break;
            }
        }

        Device.Vk.UpdateDescriptorSets(Device.Device, (uint)bindings.Length, writes, 0, null);
        return set;
    }

    /// <summary>
    /// A set that lives as long as the context (set 1 of legacy programs: one per pair of constant chunks).
    /// </summary>
    public GpuSet AllocatePersistentSet(GpuSetLayout layout)
    {
        var vkLayout = Shaders.VkLayout(layout);
        var sizes = stackalloc DescriptorPoolSize[]
        {
            new(DescriptorType.UniformBufferDynamic, 2048),
            new(DescriptorType.StorageBufferDynamic, 512),
            new(DescriptorType.StorageBuffer, 512),
        };
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (_persistentPools.Count > 0)
            {
                var ai = new DescriptorSetAllocateInfo
                {
                    SType = StructureType.DescriptorSetAllocateInfo,
                    DescriptorPool = _persistentPools[^1],
                    DescriptorSetCount = 1,
                    PSetLayouts = &vkLayout,
                };
                DescriptorSet set;
                if (Device.Vk.AllocateDescriptorSets(Device.Device, &ai, &set) == Result.Success) return new GpuSet(Device.AddSet(set));
            }

            var pi = new DescriptorPoolCreateInfo
            {
                SType = StructureType.DescriptorPoolCreateInfo, MaxSets = 1024, PoolSizeCount = 3, PPoolSizes = sizes,
            };
            VulkanException.Check(Device.Vk.CreateDescriptorPool(Device.Device, &pi, null, out var fresh), "vkCreateDescriptorPool");
            _persistentPools.Add(fresh);
        }

        throw new InvalidOperationException("descriptor set allocation failed");
    }

    /// <summary>
    /// A set with one uniform buffer in it, whose offset into the buffer is given when the set is bound (the constants block: the engine's per-frame
    /// constants at a chosen offset).
    /// </summary>
    public GpuSet AllocateConstantSet(GpuSetLayout layout, GpuBuffer buffer, ulong size)
    {
        var set = AllocatePersistentSet(layout);
        var info = new DescriptorBufferInfo(Device.BufferAt(buffer.Index), 0, size);
        var write = new WriteDescriptorSet
        {
            SType = StructureType.WriteDescriptorSet,
            DstSet = Device.SetAt(set.Index),
            DstBinding = 0,
            DescriptorCount = 1,
            DescriptorType = DescriptorType.UniformBufferDynamic,
            PBufferInfo = &info,
        };
        Device.Vk.UpdateDescriptorSets(Device.Device, 1, &write, 0, null);
        return set;
    }

    /// <summary>
    /// Destroys the persistent descriptor pools (their sets go with them).
    /// </summary>
    void DisposeSets()
    {
        foreach (var p in _persistentPools) Device.Vk.DestroyDescriptorPool(Device.Device, p, null);

        _persistentPools.Clear();
    }

    #endregion

    #region Resources

    /// <summary>
    /// A new texture: the Vulkan image and its transition into GENERAL layout (recorded on the frame's pre-frame buffer while a frame is open, or
    /// submitted at once when none is).
    /// </summary>
    public GpuTexture CreateTexture(TextureDesc desc) => CreateTexture(desc, default);

    /// <summary>
    /// A new texture whose transition is recorded into <paramref name="cmd"/> (or the frame's pre-frame buffer when <paramref name="cmd"/> is empty
    /// and a frame is open) instead of submitted at once.
    /// </summary>
    internal GpuTexture CreateTexture(TextureDesc desc, CommandBuffer cmd)
    {
        var info = ImageInfo(desc);
        var aspect = GlConventions.VkAspect(desc);
        string name = desc.Name.Length > 0 ? desc.Name : "native texture";
        bool aliased = desc.Transient is not null && Device.Allocator.Transient.Enabled;
        var image = aliased
            ? Device.Allocator.CreateAliasedImage(in info, desc.Transient!.Value, aspect, name)
            : Device.Allocator.CreateImage(in info, MemoryKind.DeviceLocal, name, desc.Streamed);
        var initialLayout = InitialLayoutFor(desc);
        int texIndex = Device.AddTexture(image.Image, image, owned: true, desc, initialLayout);
        if (aliased && image.TransientSlot is { } slot)
        {
            slot.TextureIndex = texIndex;
            slot.InitialLayout = initialLayout;
        }

        bool immediate = cmd.Handle == 0 && !Frame.Open;
        var cb = immediate ? Device.BeginImmediate() : cmd.Handle != 0 ? cmd : Frame.PreFrame.Handle;
        if (aliased && Frame.Open && cb.Handle == Frame.Commands.Handle.Handle)
        {
            Device.Allocator.Transient.RecordAcquireBarrier(cb, image.Image, aspect, initialLayout, texIndex);
        }
        else
        {
            TransitionFromUndefined(Device.Vk, cb, image.Image, aspect, initialLayout);
            if (immediate) Device.EndImmediate(cb);
            if (aliased && Frame.Open)
                Device.Allocator.Transient.RecordAcquireBarrier(Frame.Commands.Handle, image.Image, aspect, initialLayout, texIndex);
        }

        return new GpuTexture(this, desc, texIndex);
    }

    /// <summary>
    /// Transitions every live aliased image whose <see cref="TransientLifetime.First"/> equals <paramref name="phase"/>
    /// from <c>UNDEFINED</c> to its initial layout with a batched aliasing barrier on the frame's command buffer.
    /// </summary>
    public void BeginTransientPhase(TransientPhase phase)
    {
        if (!Frame.Open) return;

        Device.Allocator.Transient.BeginPhase(Frame.Commands.Handle, phase, Frame.Number);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A streamed texture of <see cref="GpuAllocator.OwnMemoryBytes"/> or more gets memory of its own here (the slow vkAllocateMemory is the
    /// worker's).
    /// </remarks>
    public GpuTexture? CreateTextureOffThread(TextureDesc desc)
    {
        var info = ImageInfo(desc);
        var image = Device.Allocator.CreateImage(in info, MemoryKind.DeviceLocal, desc.Name.Length > 0 ? desc.Name : "native texture", desc.Streamed,
            ownMemory: true);
        return new GpuTexture(this, desc, Device.AddTexture(image.Image, image, owned: true, desc, InitialLayoutFor(desc)));
    }

    /// <summary>
    /// Records the transition of a texture made by <see cref="CreateTextureOffThread"/> into its initial layout.
    /// </summary>
    internal void InitTexture(GpuTexture texture, CommandBuffer cmd)
    {
        var initial = InitialLayoutFor(texture.Desc);
        TransitionFromUndefined(Device.Vk, cmd, Device.TextureAt(texture.Index).Image, GlConventions.VkAspect(texture.Desc), initial);
        Device.ResetTextureLayout(texture.Index, initial);
    }

    /// <summary>
    /// A view of a texture's level and layer range (the device cuts it and keeps it).
    /// </summary>
    public GpuView View(GpuTexture texture, int baseLevel, int levels, int baseLayer, int layers, GpuViewType type, GpuSwizzle swizzle) =>
        Device.View(texture, baseLevel, levels, baseLayer, layers, type, swizzle);

    /// <summary>
    /// Releases a texture: the views cut on it, then the image.
    /// </summary>
    public void ReleaseTexture(GpuTexture texture) => Device.ReleaseTexture(texture.Index);

    /// <summary>
    /// A new device-local buffer.
    /// </summary>
    public GpuBuffer CreateBuffer(ulong size, BufferUse use, string name)
    {
        var buffer = Device.Allocator.CreateBuffer(Math.Max(size, 4), DeviceBuffer.Usage(use) | BufferUsageFlags.TransferDstBit, MemoryKind.DeviceLocal,
            name);
        return buffer.Handle;
    }

    /// <summary>
    /// Releases a device-local buffer (once every frame that could use it has finished).
    /// </summary>
    public void ReleaseBuffer(GpuBuffer buffer)
    {
        var entry = Device.BufferEntryAt(buffer.Index);
        if (entry.Allocation is { } allocation) Device.DeferFree(allocation);
    }

    /// <summary>
    /// A texture over someone else's image (the interop's export of a GL texture): the image is not ours to free.
    /// </summary>
    internal GpuTexture BorrowTexture(TextureDesc desc, Image image, ImageLayout? initialLayout = null)
    {
        var layout = initialLayout ?? (Device.OptimalLayouts ? Device.ReadLayout(desc) : ImageLayout.General);
        return new(this, desc, Device.AddTexture(image, null, owned: false, desc, layout));
    }

    /// <summary>
    /// Initial Vulkan layout for a newly created texture in the active layout mode.
    /// </summary>
    internal ImageLayout InitialLayoutFor(TextureDesc desc)
    {
        if (!Device.OptimalLayouts) return ImageLayout.General;
        if (desc.Use.HasFlag(TextureUse.Sampled)) return Device.ReadLayout(desc);
        if (desc.Use.HasFlag(TextureUse.Storage)) return ImageLayout.General;
        if (desc.Use.HasFlag(TextureUse.ShadingRate)) return Device.ShadingRateLayout;
        if (desc.Use.HasFlag(TextureUse.ColourTarget)) return Device.ColorAttachmentLayout;
        if (desc.Use.HasFlag(TextureUse.DepthTarget)) return Device.DepthAttachmentLayout();
        if (desc.Use.HasFlag(TextureUse.TransferDst)) return Device.TransferDstLayout;
        return Device.TransferSrcLayout;
    }

    /// <summary>
    /// The Vulkan image create info of a texture description: a 2D optimal-tiling image (six layers per cube), its usage from the description's uses.
    /// </summary>
    static ImageCreateInfo ImageInfo(TextureDesc desc)
    {
        var usage = (ImageUsageFlags)0;
        if (desc.Use.HasFlag(TextureUse.Sampled)) usage |= ImageUsageFlags.SampledBit;
        if (desc.Use.HasFlag(TextureUse.Storage)) usage |= ImageUsageFlags.StorageBit;
        if (desc.Use.HasFlag(TextureUse.ColourTarget)) usage |= ImageUsageFlags.ColorAttachmentBit;
        if (desc.Use.HasFlag(TextureUse.DepthTarget)) usage |= ImageUsageFlags.DepthStencilAttachmentBit;
        if (desc.Use.HasFlag(TextureUse.TransferSrc)) usage |= ImageUsageFlags.TransferSrcBit;
        if (desc.Use.HasFlag(TextureUse.TransferDst)) usage |= ImageUsageFlags.TransferDstBit;
        if (desc.Use.HasFlag(TextureUse.ShadingRate)) usage |= ImageUsageFlags.FragmentShadingRateAttachmentBitKhr;
        int layers = desc.Kind == TextureKind.Cube ? 6 * Math.Max(desc.Layers, 1) : desc.Layers;
        return new ImageCreateInfo
        {
            SType = StructureType.ImageCreateInfo,
            ImageType = ImageType.Type2D,
            Format = GlConventions.VkFormat(desc.Format),
            Extent = new Extent3D((uint)desc.Width, (uint)desc.Height, 1),
            MipLevels = (uint)desc.Levels,
            ArrayLayers = (uint)layers,
            Samples = (SampleCountFlags)desc.Samples,
            Tiling = ImageTiling.Optimal,
            Usage = usage,
            SharingMode = SharingMode.Exclusive,
            InitialLayout = ImageLayout.Undefined,
            Flags = desc.Kind == TextureKind.Cube ? ImageCreateFlags.CreateCubeCompatibleBit : 0,
        };
    }

    /// <summary>
    /// Records a barrier moving a whole image from undefined to GENERAL layout (everything after waits on it).
    /// </summary>
    internal static void ToGeneral(Vk vk, CommandBuffer cb, Image image, ImageAspectFlags aspect) =>
        TransitionFromUndefined(vk, cb, image, aspect, ImageLayout.General);

    /// <summary>
    /// Records a barrier moving a whole image from undefined to <paramref name="targetLayout"/> (everything after waits on it).
    /// </summary>
    internal static void TransitionFromUndefined(Vk vk, CommandBuffer cb, Image image, ImageAspectFlags aspect, ImageLayout targetLayout)
    {
        var barrier = new ImageMemoryBarrier2
        {
            SType = StructureType.ImageMemoryBarrier2,
            SrcStageMask = PipelineStageFlags2.None,
            SrcAccessMask = AccessFlags2.None,
            DstStageMask = PipelineStageFlags2.AllCommandsBit,
            DstAccessMask = AccessFlags2.MemoryReadBit | AccessFlags2.MemoryWriteBit,
            OldLayout = ImageLayout.Undefined,
            NewLayout = targetLayout,
            SrcQueueFamilyIndex = Vk.QueueFamilyIgnored,
            DstQueueFamilyIndex = Vk.QueueFamilyIgnored,
            Image = image,
            SubresourceRange = new ImageSubresourceRange(aspect, 0, Vk.RemainingMipLevels, 0, Vk.RemainingArrayLayers),
        };
        var info = new DependencyInfo { SType = StructureType.DependencyInfo, ImageMemoryBarrierCount = 1, PImageMemoryBarriers = &barrier };
        vk.CmdPipelineBarrier2(cb, &info);
    }

    #endregion

    #region Layout tracking

    /// <summary>
    /// Subresources written or moved out of read layout during the currently open native segment or immediate batch.
    /// </summary>
    readonly HashSet<TouchedSubresource> _segmentTouched = [];

    /// <summary>
    /// Subresources written or moved out of read layout during the open frame's upload/pre-frame command buffer.
    /// </summary>
    readonly HashSet<TouchedSubresource> _preFrameTouched = [];

    /// <summary>
    /// Reusable scratch barrier list for end-of-segment and end-of-upload layout restoration.
    /// </summary>
    readonly List<ImageMemoryBarrier2> _endLayoutBarriers = [];

    /// <summary>
    /// Returns the touched-subresource tracking set corresponding to <paramref name="list"/> (<see cref="_preFrameTouched"/> or
    /// <see cref="_segmentTouched"/>).
    /// </summary>
    internal HashSet<TouchedSubresource> TouchedSet(CommandList list) => list.IsPreFrame ? _preFrameTouched : _segmentTouched;

    /// <summary>
    /// Records a subresource box of a sampled texture as requiring restoration to read layout before subsequent passes/frames read it.
    /// </summary>
    internal void RecordTouched(CommandList list, GpuTexture texture, int baseLevel = 0, int levels = 0, int baseLayer = 0, int layers = 0)
    {
        if (!Device.OptimalLayouts || (texture.Desc.Use & TextureUse.Sampled) == 0) return;

        int totalLayers = texture.Desc.Kind == TextureKind.Cube ? 6 * Math.Max(texture.Desc.Layers, 1) : Math.Max(texture.Desc.Layers, 1);
        int l = layers <= 0 ? totalLayers - baseLayer : layers;
        int m = levels <= 0 ? texture.Desc.Levels - baseLevel : levels;
        bool isDepth = texture.Desc.IsDepth && texture.Desc.Use.HasFlag(TextureUse.DepthTarget);
        var entry = new TouchedSubresource(texture.Index, baseLevel, m, baseLayer, l, isDepth);
        TouchedSet(list).Add(entry);
    }

    /// <summary>
    /// Records the subresource box of <paramref name="view"/> if its owning texture has <see cref="TextureUse.Sampled"/>.
    /// </summary>
    internal void RecordViewTouched(CommandList list, GpuView view)
    {
        if (!Device.OptimalLayouts || view.IsNull) return;

        var meta = Device.ViewMetaAt(view.Index);
        if (meta.TextureIndex <= 0 || (Device.TextureAt(meta.TextureIndex).Desc.Use & TextureUse.Sampled) == 0) return;

        var entry = new TouchedSubresource(meta.TextureIndex, meta.BaseLevel, meta.Levels, meta.BaseLayer, meta.Layers, meta.IsDepth);
        TouchedSet(list).Add(entry);
    }

    /// <summary>
    /// Transitions any subresources remaining in the touched set for <paramref name="segment"/> back to their read layout on
    /// <paramref name="segment"/>.
    /// </summary>
    internal void EndSegmentLayouts(CommandList segment) => FlushTouchedToRead(segment.Handle, TouchedSet(segment));

    /// <summary>
    /// Transitions any subresources remaining in <see cref="_preFrameTouched"/> back to their read layout on <paramref name="upload"/>.
    /// </summary>
    internal void EndPreFrameLayouts(CommandBuffer upload) => FlushTouchedToRead(upload, _preFrameTouched);

    /// <summary>
    /// Transitions all <paramref name="touched"/> entries back to their read layout on <paramref name="cb"/> and clears the set.
    /// </summary>
    void FlushTouchedToRead(CommandBuffer cb, HashSet<TouchedSubresource> touched)
    {
        if (!Device.OptimalLayouts || touched.Count == 0)
        {
            touched.Clear();
            return;
        }

        _endLayoutBarriers.Clear();
        foreach (var t in touched)
        {
            Device.PlanTransition(t.TextureIndex, t.BaseLevel, t.Levels, t.BaseLayer, t.Layers,
                Device.ReadLayout(t.IsDepth), PipelineStageFlags2.AllCommandsBit, AccessFlags2.ShaderReadBit, _endLayoutBarriers);
        }

        FlushBarriers(Device.Vk, cb, _endLayoutBarriers);
        touched.Clear();
    }

    /// <summary>
    /// Emits a single batched <c>vkCmdPipelineBarrier2</c> for <paramref name="barriers"/> and clears the list.
    /// </summary>
    internal static void FlushBarriers(Vk vk, CommandBuffer cb, List<ImageMemoryBarrier2> barriers)
    {
        if (barriers.Count == 0) return;

        var span = CollectionsMarshal.AsSpan(barriers);
        fixed (ImageMemoryBarrier2* p = span)
        {
            var dep = new DependencyInfo
            {
                SType = StructureType.DependencyInfo,
                ImageMemoryBarrierCount = (uint)barriers.Count,
                PImageMemoryBarriers = p,
            };
            vk.CmdPipelineBarrier2(cb, &dep);
        }

        barriers.Clear();
    }

    #endregion

    #region Stand-ins

    /// <summary>
    /// The stand-in textures a sampler reads when nothing is bound (<see cref="StandInTextures"/>).
    /// </summary>
    readonly StandInTextures _standIns;

    /// <summary>
    /// The stand-in's index in the bindless 2D float array (what a 2D sampler with nothing bound reads, <see cref="Dummy"/>), registered once.
    /// </summary>
    public uint StandIn2D => _standIns.StandIn2D;

    /// <summary>
    /// The generic attribute value a disabled vertex input reads (<see cref="GpuDefaults.DummyVertex"/>).
    /// </summary>
    public GpuBuffer DummyVertex => Defaults.DummyVertex.Handle;

    /// <summary>
    /// The stand-in a sampler reads when nothing is bound: (0, 0, 0, 1), or depth 1 for a shadow sampler.
    /// </summary>
    public SampledTexture Dummy(SamplerInfo sampler) => _standIns.For(sampler);

    #endregion

    #region Host recording

    /// <summary>
    /// The pooled jobs that record a clear as a segment of its own while the host takes secondaries.
    /// </summary>
    readonly JobPool<ClearJob> _clearJobs = new();

    /// <summary>
    /// Records a prepared guest segment into the pass being drawn now (docs/renderer-native.md 6.2, wave 4): inside a host's rendering with
    /// secondaries (<see cref="GpuFrame.Parallel"/>) it is queued and recorded when the host ends it, in this order, possibly on a job thread;
    /// otherwise at once into the host's open pass, as a guest segment (<see cref="BeginGuest"/>). Either way <see cref="RecordJob.Record"/> runs
    /// with <see cref="RenderJobs.InJob"/> set, so a job that reaches for render-thread state throws.
    /// </summary>
    public void Record(string label, RecordJob job)
    {
        if (Frame.Parallel.Open)
        {
            Frame.Parallel.Add(label, job);
            return;
        }

        var cmd = BeginGuest(label);
        RenderJobs.SetInJob(true);
        try
        {
            job.Record(cmd);
        }
        finally
        {
            RenderJobs.SetInJob(false);
            EndGuest(cmd);
        }

        job.Release();
    }

    /// <summary>
    /// A host's partial depth clear (<see cref="CommandList.ClearDepth"/>: a shadow tile, the depth between slices) in its place among the guests:
    /// into <paramref name="host"/>'s rendering, or, while it takes secondaries, as a segment of its own (a primary may record nothing else inside
    /// such a rendering).
    /// </summary>
    public void ClearDepth(IGpuCommandList host, float value, PixelRect rect) => Clear(host, false, default, true, value, rect);

    /// <summary>
    /// As <see cref="ClearDepth"/> for the colour and / or depth attachment (<see cref="CommandList.Clear"/>).
    /// </summary>
    public void Clear(IGpuCommandList host, bool colour, ClearColour colourValue, bool depth, float depthValue, PixelRect rect)
    {
        if (!Frame.Parallel.Open)
        {
            host.Clear(colour, colourValue, depth, depthValue, rect);
            return;
        }

        var job = _clearJobs.Rent();
        (job.Owner, job.Colour, job.ColourValue, job.Depth, job.DepthValue, job.Rect) = (this, colour, colourValue, depth, depthValue, rect);
        Frame.Parallel.Add(depth && !colour ? "clear depth" : "clear", job);
    }

    /// <summary>
    /// A clear recorded as a guest segment, returned to its owner's pool when done.
    /// </summary>
    sealed class ClearJob : RecordJob
    {
        /// <summary>
        /// The context whose pool the job returns to.
        /// </summary>
        public GpuContext Owner = null!;
        /// <summary>
        /// Whether the colour and the depth attachment are cleared.
        /// </summary>
        public bool Colour, Depth;
        /// <summary>
        /// The colour value.
        /// </summary>
        public ClearColour ColourValue;
        /// <summary>
        /// The depth value.
        /// </summary>
        public float DepthValue;
        /// <summary>
        /// The rectangle cleared, in pixels.
        /// </summary>
        public PixelRect Rect;

        public override void Record(IGpuCommandList cmd) => cmd.Clear(Colour, ColourValue, Depth, DepthValue, Rect);

        public override void Release() => Owner._clearJobs.Return(this);
    }

    #endregion
}
