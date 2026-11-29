/* Copyright 2026 Jinu Park d/b/a Bluecurrent
 * SPDX-License-Identifier: Apache-2.0
 */
#include "bc_viewport.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ABI_SIZE(type, constant) typedef char check_##type[(sizeof(type) == (constant)) ? 1 : -1]
#define ABI_OFFSET(type, field, constant) typedef char check_##type##_##field[(offsetof(type, field) == (constant)) ? 1 : -1]
ABI_SIZE(BcStatus, BC_STATUS_SIZE);
ABI_SIZE(BcHeadlessDesc, BC_HEADLESS_DESC_SIZE);
ABI_SIZE(BcSurfaceDesc, BC_SURFACE_DESC_SIZE);
ABI_SIZE(BcArrayResult, BC_ARRAY_RESULT_SIZE);
ABI_SIZE(BcCameraInfo, BC_CAMERA_INFO_SIZE);
ABI_SIZE(BcPickResult, BC_PICK_RESULT_SIZE);
ABI_SIZE(BcPointerEvent, BC_POINTER_EVENT_SIZE);
ABI_SIZE(BcScrollEvent, BC_SCROLL_EVENT_SIZE);
ABI_SIZE(BcAuxEvent, BC_AUX_EVENT_SIZE);
ABI_SIZE(BcInputAction, BC_INPUT_ACTION_SIZE);
ABI_SIZE(BcHooks, BC_HOOKS_SIZE);
ABI_SIZE(BcIdPair, BC_ID_PAIR_SIZE);
ABI_SIZE(BcStepFace, BC_STEP_FACE_SIZE);
ABI_OFFSET(BcSurfaceDesc, window, BC_SURFACE_WINDOW_OFFSET);
ABI_OFFSET(BcPickResult, world, BC_PICK_WORLD_OFFSET);
ABI_OFFSET(BcPointerEvent, timestamp_ms, BC_POINTER_TIMESTAMP_OFFSET);
ABI_OFFSET(BcScrollEvent, x, BC_SCROLL_X_OFFSET);
ABI_OFFSET(BcInputAction, values, BC_ACTION_VALUES_OFFSET);
ABI_OFFSET(BcHooks, planes, BC_HOOK_PLANES_OFFSET);
ABI_OFFSET(BcHooks, old_alpha, BC_HOOK_OLD_ALPHA_OFFSET);

#define CHECK(expr) do { \
    BcStatus status_ = (expr); \
    if (status_ != BC_OK) { \
        const char *message_ = NULL; \
        (void)bc_viewport_last_error_message(&message_); \
        fprintf(stderr, "%s: status=%d %s\n", #expr, (int)status_, \
            message_ != NULL ? message_ : ""); \
        return 1; \
    } \
} while (0)

/* Fixture envelope: three little-endian u64 lengths followed by the three
 * independently encoded SLART001 artifacts (mesh, EBOM, audit). */
static uint64_t read_u64(const unsigned char *p)
{
    uint64_t v = 0;
    size_t i;
    for (i = 0; i < 8; ++i) {
        v |= (uint64_t)p[i] << (8 * i);
    }
    return v;
}

int main(int argc, char **argv)
{
    FILE *file;
    long file_size;
    unsigned char *data;
    size_t lengths[3], i, offset;
    const unsigned char *sections[3];
    BcHeadlessDesc desc = { BC_HEADLESS_DESC_SIZE, 128, 96, 0, 0, {0, 0, 0} };
    BcViewportHandle *handle = NULL;
    BcArrayResult result, metadata_result;
    BcPickResult pick;
    unsigned char *rgba, *png;
    BcIdPair *pairs;
    BcStepFace *metadata;
    size_t pixel;
    double x, y;
    if (argc != 2 || bc_viewport_abi_version() != BC_VIEWPORT_ABI_VERSION) {
        return 2;
    }
    /* The 0x00010100 minor extension keeps every 0x00010000 value. */
    if (BC_VIEWPORT_ABI_VERSION != UINT32_C(0x00010100) ||
        bc_viewport_abi_version() < UINT32_C(0x00010100)) {
        return 18;
    }
    file = fopen(argv[1], "rb");
    if (file == NULL || fseek(file, 0, SEEK_END) != 0) {
        return 3;
    }
    file_size = ftell(file);
    if (file_size < 24 || fseek(file, 0, SEEK_SET) != 0) {
        return 4;
    }
    data = (unsigned char *)malloc((size_t)file_size);
    if (data == NULL || fread(data, 1, (size_t)file_size, file) != (size_t)file_size) {
        return 5;
    }
    (void)fclose(file);
    offset = 24;
    for (i = 0; i < 3; ++i) {
        uint64_t length = read_u64(data + i * 8);
        if (length > (uint64_t)((size_t)file_size - offset)) {
            return 6;
        }
        lengths[i] = (size_t)length;
        sections[i] = data + offset;
        offset += lengths[i];
    }
    CHECK(bc_viewport_create_headless(&desc, &handle));
    /* A headless handle has no surface: present must be WRONG_STATE, both
     * before and after a scene exists, and must never touch the readback path. */
    if (bc_viewport_present(handle) != BC_STATUS_WRONG_STATE) {
        return 19;
    }
    CHECK(bc_viewport_load_scene(handle, sections[0], lengths[0],
        sections[1], lengths[1], sections[2], lengths[2]));
    if (bc_viewport_present(handle) != BC_STATUS_WRONG_STATE) {
        return 20;
    }
    free(data);
    CHECK(bc_viewport_render(handle, NULL, 0, &result));
    if (result.required != 128 * 96 * 4 || result.truncated != 1) {
        return 7;
    }
    rgba = (unsigned char *)malloc((size_t)result.required);
    if (rgba == NULL) {
        return 8;
    }
    CHECK(bc_viewport_render(handle, rgba, (size_t)result.required, &result));
    if (result.truncated != 0 || result.written != 128 * 96 * 4) {
        return 9;
    }
    CHECK(bc_viewport_capture_color(handle, 128, 96, 0, rgba, 128 * 96 * 4, &result));
    CHECK(bc_viewport_capture_color(handle, 128, 96, 1, NULL, 0, &result));
    png = (unsigned char *)malloc((size_t)result.required);
    if (png == NULL) {
        return 10;
    }
    CHECK(bc_viewport_capture_color(handle, 128, 96, 1, png, (size_t)result.required, &result));
    if (result.written < 8 || memcmp(png, "\211PNG\r\n\032\n", 8) != 0) {
        return 11;
    }
    CHECK(bc_viewport_capture_ids(handle, 128, 96, NULL, 0, &result,
        NULL, 0, &metadata_result));
    if (result.required != 128 * 96 || metadata_result.required == 0) {
        return 12;
    }
    pairs = (BcIdPair *)malloc((size_t)result.required * sizeof(*pairs));
    metadata = (BcStepFace *)malloc((size_t)metadata_result.required * sizeof(*metadata));
    if (pairs == NULL || metadata == NULL) {
        return 13;
    }
    CHECK(bc_viewport_capture_ids(handle, 128, 96, pairs, (size_t)result.required,
        &result, metadata, (size_t)metadata_result.required, &metadata_result));
    for (pixel = 0; pixel < 128 * 96; ++pixel) {
        if (pairs[pixel].instance_id != 0) {
            break;
        }
    }
    if (pixel == 128 * 96) {
        return 14;
    }
    x = (double)(pixel % 128) + 0.5;
    y = (double)(pixel / 128) + 0.5;
    CHECK(bc_viewport_pick(handle, x, y, 1, 0, &pick));
    if (pick.found != 1 || pick.instance_id != pairs[pixel].instance_id ||
        pick.local_face_id != pairs[pixel].local_face_id || pick.step_face_id == 0) {
        return 15;
    }
    CHECK(bc_viewport_set_explode(handle, 0.6f, 1));
    CHECK(bc_viewport_render(handle, rgba, 128 * 96 * 4, &result));
    if (bc_viewport_pick(handle, 0, 0, UINT32_MAX, 0, &pick) != BC_STATUS_INVALID_ARGUMENT ||
        bc_viewport_render(handle, NULL, 1, &result) != BC_STATUS_INVALID_ARGUMENT) {
        return 16;
    }
    CHECK(bc_viewport_destroy(handle));
    CHECK(bc_viewport_destroy(handle));
    if (bc_viewport_fit(handle) != BC_STATUS_WRONG_STATE) {
        return 17;
    }
    free(rgba);
    free(png);
    free(pairs);
    free(metadata);
    puts("C99 smoke: create/load/render/pick/color/PNG/reportIDs/explode/present/ABI/destroy PASS");
    return 0;
}
