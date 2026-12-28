// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
﻿using System;
using System.Threading;

namespace TensorSharp
{
    /// <summary>
    /// Provides a thread safe reference counting implementation. Inheritors need only implement the Destroy() method,
    /// which will be called when the reference count reaches zero. The reference count automatically starts at 1.
    /// </summary>

    [Serializable]
    public abstract class RefCounted
    {
        private int refCount = 1;

        /// <summary>
        /// Construct a new reference counted object. The reference count automatically starts at 1.
        /// </summary>
        public RefCounted()
        {
        }

        ~RefCounted()
        {
            if (refCount > 0)
            {
                s_finalizing = true;
                try { Destroy(); }
                finally { s_finalizing = false; }
                refCount = 0;
            }
        }

        [ThreadStatic] private static bool s_finalizing;

        /// <summary>Whether <see cref="Destroy"/> runs on the finalizer's thread, for an object that nobody released: beside whatever
        /// the other threads do, a step on a device among them.</summary>
        protected static bool Finalizing => s_finalizing;

        /// <summary>
        /// This method is called when the reference count reaches zero. It will be called at most once to allow subclasses to release resources.
        /// </summary>
        protected abstract void Destroy();

        /// <summary>
        /// Returns true if the object has already been destroyed; false otherwise.
        /// </summary>
        /// <returns>true if the object is destroyed; false otherwise.</returns>
        protected bool IsDestroyed()
        {
            return refCount == 0;
        }

        /// <summary>
        /// Throws an exception if the object has been destroyed, otherwise does nothing.
        /// </summary>
        protected void ThrowIfDestroyed()
        {
            if (IsDestroyed())
            {
                throw new InvalidOperationException("Reference counted object has been destroyed");
            }
        }

        protected int GetCurrentRefCount()
        {
            return refCount;
        }

        /// <summary>
        /// Increments the reference count. If the object has previously been destroyed, an exception is thrown.
        /// </summary>
        public void AddRef()
        {
            int curRefCount;
            int original;
            SpinWait spin = new SpinWait();
            while (true)
            {
                curRefCount = refCount;
                if (curRefCount == 0)
                {
                    throw new InvalidOperationException("Cannot AddRef - object has already been destroyed");
                }

                int desiredRefCount = curRefCount + 1;
                original = Interlocked.CompareExchange(ref refCount, desiredRefCount, curRefCount);
                if (original == curRefCount)
                {
                    break;
                }

                spin.SpinOnce();
            }
        }

        /// <summary>
        /// Decrements the reference count. If the reference count reaches zero, the object is destroyed.
        /// If the object has previously been destroyed, an exception is thrown.
        /// </summary>
        public void Release()
        {
            int original;
            int curRefCount;
            int desiredRefCount;
            SpinWait spin = new SpinWait();
            while (true)
            {
                curRefCount = refCount;
                if (curRefCount == 0)
                {
                    throw new InvalidOperationException("Cannot release object - object has already been destroyed");
                }

                // Derived from the value the exchange compares against: re-reading refCount here let a
                // concurrent AddRef/Release pair in between store a count one too low.
                desiredRefCount = curRefCount - 1;
                original = Interlocked.CompareExchange(ref refCount, desiredRefCount, curRefCount);
                if (original == curRefCount)
                {
                    break;
                }

                spin.SpinOnce();
            }

            // Only the release that took the count to zero destroys; re-reading refCount let two
            // concurrent final releases both see zero.
            if (desiredRefCount == 0)
            {
                Destroy();
            }
        }
    }
}
