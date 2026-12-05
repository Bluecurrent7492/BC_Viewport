// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Buffer readback that is the same code on native and wasm32: native waits for
//! the submission on the device, the browser resolves the mapping from its event
//! loop, and the async caller just awaits.

use crate::GpuError;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

#[derive(Default)]
struct MapSlot {
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

/// Dropping before completion unmaps, so a cancelled browser readback never
/// leaves the reused buffer mapped for the next frame.
struct MapWait {
    slot: Arc<Mutex<MapSlot>>,
    buffer: wgpu::Buffer,
    finished: bool,
}

impl Drop for MapWait {
    fn drop(&mut self) {
        if !self.finished {
            self.buffer.unmap();
        }
    }
}

impl Future for MapWait {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut slot = this.slot.lock().expect("map slot poisoned");
        match slot.result.take() {
            Some(result) => {
                this.finished = true;
                Poll::Ready(result)
            }
            None => {
                slot.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// Maps all of `buffer` for reading once `submission` has completed. The caller
/// reads `get_mapped_range` and then unmaps.
pub(crate) async fn map_read(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
) -> Result<(), GpuError> {
    let slot = Arc::new(Mutex::new(MapSlot::default()));
    let callback_slot = Arc::clone(&slot);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let mut slot = callback_slot.lock().expect("map slot poisoned");
            slot.result = Some(result);
            if let Some(waker) = slot.waker.take() {
                waker.wake();
            }
        });
    // wasm32 cannot block: the browser delivers the mapping from its event loop.
    #[cfg(not(target_arch = "wasm32"))]
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .map_err(|e| GpuError(e.to_string()))?;
    #[cfg(target_arch = "wasm32")]
    let _ = (device, submission);
    MapWait {
        slot,
        buffer: buffer.clone(),
        finished: false,
    }
    .await
    .map_err(|e| GpuError(e.to_string()))
}
