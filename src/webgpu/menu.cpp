#include "menu.hpp"
#include "window.hpp"

#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_wgpu.h"

#include <stdexcept>

Menu::Menu(const Gpu& gpu, const Window& window) : window(window) {
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::GetIO().IniFilename = nullptr;

  ImGui_ImplWGPU_InitInfo info;
  info.Device = gpu.device;
  info.RenderTargetFormat = window.surfaceFormat();
  // The GLFW backend passes events on to the window's own callbacks.
  if (!ImGui_ImplGlfw_InitForOther(window.handle(), true) || !ImGui_ImplWGPU_Init(&info))
    throw std::runtime_error("Unable to initialize the menus");
}

Menu::~Menu() {
  ImGui_ImplWGPU_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
}

static void drawFps() {
  ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_Always);
  ImGui::SetNextWindowBgAlpha(0.5F);
  ImGui::Begin("FPS", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                   ImGuiWindowFlags_NoInputs);
  ImGui::Text("Render: %.1f FPS", ImGui::GetIO().Framerate);
  ImGui::End();
}

static void drawSettings(Settings& settings) {
  ImGui::SetNextWindowPos(ImVec2(10, 45), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize(ImVec2(340, 120), ImGuiCond_FirstUseEver);
  ImGui::Begin("Settings");
  ImGui::PushItemWidth(-130.0F); // Room for the labels.

  // Slide in steps of 10, but show the value.
  constexpr int STEP = 10;
  int index = settings.ticks_per_second / STEP;
  if (ImGui::SliderInt("Ticks per second", &index, 0, MAX_WORLD_TICK_RATE / STEP,
                       std::to_string(settings.ticks_per_second).c_str(),
                       ImGuiSliderFlags_NoInput))
    settings.ticks_per_second = index * STEP;

  const unsigned min_distance = 1, max_distance = 500;
  ImGui::SliderScalar("Render distance", ImGuiDataType_U32, &settings.render_distance,
                      &min_distance, &max_distance, nullptr, ImGuiSliderFlags_AlwaysClamp);
  const double min_sensitivity = 0.0005, max_sensitivity = 0.02;
  ImGui::SliderScalar("Mouse sensitivity", ImGuiDataType_Double, &settings.mouse_sensitivity,
                      &min_sensitivity, &max_sensitivity, "%.4f", ImGuiSliderFlags_AlwaysClamp);

  ImGui::PopItemWidth();
  ImGui::End();
}

// The crosshair, with the element, radius and last placement result under it.
static void drawCrosshair(const Settings& settings) {
  const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
  ImDrawList* draw = ImGui::GetForegroundDrawList();
  constexpr float ARM = 8.0F;
  constexpr ImU32 WHITE = IM_COL32(255, 255, 255, 240);
  draw->AddLine(ImVec2(center.x - ARM, center.y), ImVec2(center.x + ARM, center.y), WHITE, 3.0F);
  draw->AddLine(ImVec2(center.x, center.y - ARM), ImVec2(center.x, center.y + ARM), WHITE, 3.0F);

  float y = center.y + 18.0F;
  const auto drawCentered = [&](const std::string& text, ImU32 color) {
    const ImVec2 size = ImGui::CalcTextSize(text.c_str());
    const ImVec2 at(center.x - size.x * 0.5F, y);
    draw->AddText(ImVec2(at.x + 1, at.y + 1), IM_COL32(0, 0, 0, 255), text.c_str());
    draw->AddText(at, color, text.c_str());
    y += size.y + 5.0F;
  };
  drawCentered(ELEMENT_NAMES[static_cast<int>(settings.element)], IM_COL32(101, 210, 154, 255));
  drawCentered("Radius " + std::to_string(settings.radius), WHITE);
  drawCentered(settings.status, WHITE);
}

void Menu::render(WGPUCommandEncoder encoder, WGPUTextureView target, Settings& settings) {
  ImGui_ImplWGPU_NewFrame();
  ImGui_ImplGlfw_NewFrame();
  ImGui::NewFrame();
  drawFps();
  drawSettings(settings);
  if (window.captured()) drawCrosshair(settings);
  ImGui::Render();

  WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
  color.view = target;
  color.loadOp = WGPULoadOp_Load;
  color.storeOp = WGPUStoreOp_Store;
  WGPURenderPassDescriptor descriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  descriptor.colorAttachmentCount = 1;
  descriptor.colorAttachments = &color;
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &descriptor);
  ImGui_ImplWGPU_RenderDrawData(ImGui::GetDrawData(), pass);
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}
